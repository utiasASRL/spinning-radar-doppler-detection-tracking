"""The committed configs load, stay consistent with each other, and build their detector."""
from pathlib import Path

import pytest
import yaml

from radar_det.util.config import load_config
from radar_det.data.bev import BevGrid
from radar_det.models.build import build_detector
from radar_det.models.base import Detector

RADAR = Path(__file__).resolve().parent.parent
CONFIGS = RADAR / "configs"
TRACKER = CONFIGS / "mctrack_radar.yaml"
DET_CFGS = sorted(p for p in CONFIGS.rglob("*.yaml") if p != TRACKER)
ARMS = {"rafd": ("pre_nowd", "egodopp", "egodopp_est"), "sira": ("nowd", "egodopp_gt", "egodopp_est")}


def _flat(d, pre=""):
    out = {}
    for k, v in d.items():
        out.update(_flat(v, f"{pre}{k}.") if isinstance(v, dict) else {f"{pre}{k}": v})
    return out


def _raw(name):
    return _flat(yaml.safe_load(open(CONFIGS / f"{name}.yaml")))


def _differing(a, b):
    A, B = _raw(a), _raw(b)
    return {k for k in set(A) | set(B) if A.get(k) != B.get(k)}


def test_expected_config_set():
    names = {p.stem for p in CONFIGS.glob("*.yaml")}
    arms = {f"{d}_zfull_b4_{a}{s}" for d, aa in ARMS.items() for a in aa for s in ("", "_s43", "_s44")}
    assert names == arms | {"rafd_zother3_egodopp_est", "sira_zother3_egodopp_est", "mctrack_radar"}
    assert len(list((CONFIGS / "video").glob("*.yaml"))) == 4


@pytest.mark.parametrize("path", DET_CFGS, ids=lambda p: p.stem)
def test_config_loads(path):
    cfg = load_config(str(path))
    assert cfg.data.bev.size == 1024 and cfg.data.bev.range_m == 75.2
    assert cfg.model.name in ARMS and cfg.model.n_frames == 4
    if path.parent == CONFIGS:
        assert cfg.name == path.stem
        assert cfg.eval.score_thr == 0.05 and list(cfg.eval.iou_thrs) == [0.3, 0.5, 0.7]


@pytest.mark.parametrize("det", sorted(ARMS))
def test_conditions_differ_only_in_doppler_removal(det):
    """The paper compares the three arms; any other difference would confound it."""
    base, gt, est = (f"{det}_zfull_b4_{a}" for a in ARMS[det])
    bookkeeping = {"name", "train.out_dir", "train.num_workers"}
    doppler = {"data.remove_doppler", "data.remove_doppler_velocity"}
    assert _differing(base, gt) - bookkeeping <= doppler
    assert _differing(gt, est) - bookkeeping == {"data.remove_doppler_velocity"}
    assert "data.remove_doppler" not in _raw(base)
    assert _raw(gt)["data.remove_doppler"] is True and _raw(est)["data.remove_doppler"] is True
    assert _raw(gt).get("data.remove_doppler_velocity", "gt") == "gt"      # 'gt' is the loader default
    assert _raw(est)["data.remove_doppler_velocity"] == "doppler"


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*_s4[34].yaml")), ids=lambda p: p.stem)
def test_seed_replica_differs_only_in_seed(path):
    parent, seed = path.stem[:-4], int(path.stem[-2:])
    assert _differing(path.stem, parent) == {"name", "train.out_dir", "train.seed", "train.stop_after"}
    assert _raw(path.stem)["train.seed"] == seed and _raw(parent)["train.seed"] == 42
    assert _raw(path.stem)["train.stop_after"] == {"rafd": 6, "sira": 4}[path.stem[:4]]
    assert _raw(path.stem)["train.out_dir"].endswith(path.stem)


@pytest.mark.parametrize("det", sorted(ARMS))
def test_extra_route_config_evaluates_the_estimated_velocity_model(det):
    extra, parent = f"{det}_zother3_egodopp_est", f"{det}_zfull_b4_egodopp_est"
    diff = _differing(extra, parent)
    assert not any(k.startswith(("model.", "eval.")) for k in diff)
    assert not any(k.startswith("data.remove_doppler") for k in diff)
    cfg = yaml.safe_load(open(CONFIGS / f"{extra}.yaml"))
    seqs = [s["seq"] for s in cfg["data"]["sequences"]]
    assert len(seqs) == 3 and cfg["data"]["split_routes"] == {"val": [], "test": seqs}


def test_route_split_is_held_out_and_identical_across_training_configs():
    splits = set()
    for det, arms in ARMS.items():
        for a in arms:
            cfg = yaml.safe_load(open(CONFIGS / f"{det}_zfull_b4_{a}.yaml"))
            seqs = [s["seq"] for s in cfg["data"]["sequences"]]
            val, test = cfg["data"]["split_routes"]["val"], cfg["data"]["split_routes"]["test"]
            assert len(seqs) == len(set(seqs)) == 28
            assert len(val) == len(test) == 4 and not set(val) & set(test)
            assert set(val) | set(test) <= set(seqs)
            splits.add((tuple(seqs), tuple(val), tuple(test)))
    assert len(splits) == 1


def test_video_configs_use_the_trained_architecture():
    model = yaml.safe_load(open(CONFIGS / "rafd_zfull_b4_pre_nowd.yaml"))["model"]
    test_routes = yaml.safe_load(open(CONFIGS / "rafd_zfull_b4_pre_nowd.yaml"))["data"]["split_routes"]["test"]
    seen = []
    for path in sorted((CONFIGS / "video").glob("*.yaml")):
        cfg = yaml.safe_load(open(path))
        assert {**cfg["model"], "pretrained": True} == model      # weights come from --ckpt
        seen.append(cfg["data"]["sequences"][0]["seq"])
    assert sorted(seen) == sorted(test_routes)


def test_tracker_config_is_the_lidar_one_rescaled_to_the_radar_rate():
    lidar = RADAR.parent / "LIDAR_Groundtruth" / "configs" / "zother" / "zother_mctrack.yaml"
    a, b = _flat(yaml.safe_load(open(lidar))), _flat(yaml.safe_load(open(TRACKER)))
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {
        "FRAME_RATE", "THRESHOLD.TRAJECTORY_THRE.MAX_UNMATCH_LENGTH.0",
        "THRESHOLD.TRAJECTORY_THRE.PREDICT_BBOX_LENGTH.0"}
    assert b["FRAME_RATE"] == 4


def test_tracker_cli_defaults_resolve_inside_the_repo():
    # read as text: importing the module needs ct_track, which lives in another env
    module = RADAR / "src" / "radar_det" / "track" / "mctrack_radar.py"
    src = module.read_text()
    assert "Eric_X_UTIAS_2026" not in src                     # no checkout-specific repo path
    assert 'repo = Path(__file__).resolve().parents[4]' in src
    repo = module.resolve().parents[4]
    assert (repo / "RADAR_Detection" / "configs" / "mctrack_radar.yaml") == TRACKER
    assert (repo / "LIDAR_Groundtruth" / "third_party" / "MCTrack" / "tracker").is_dir()


@pytest.mark.parametrize("name", ["rafd_zfull_b4_pre_nowd", "sira_zfull_b4_nowd"])
def test_config_builds_its_detector(name):
    cfg = load_config(str(CONFIGS / f"{name}.yaml"))
    grid = BevGrid(range_m=cfg.data.bev.range_m, size=cfg.data.bev.size)
    cfg.model.pretrained = False  # avoid a weight download in the unit test
    model = build_detector(cfg.model, grid)
    assert isinstance(model, Detector)


def test_readme_names_only_files_that_exist():
    import re
    text = (RADAR / "README.md").read_text()
    names = {m for m in re.findall(r"[\w./-]+\.(?:yaml|py|sh|md)\b", text)
             if not m.startswith("_")}                         # "_s43.yaml" is a suffix, not a file
    have = {p.name for p in RADAR.rglob("*") if p.is_file()} | {p.name for p in (RADAR.parent / "LIDAR_Groundtruth").rglob("README.md")}
    missing = sorted(n for n in names if Path(n).name not in have)
    assert missing == [], missing
    for mod in re.findall(r"python -m (radar_det\.[\w.]+)", text):
        assert (RADAR / "src" / Path(*mod.split("."))).with_suffix(".py").is_file(), mod
