"""Regression tests for the vendored repos (git submodules under third_party/) and
the model files that live inside the MS3D checkout.

The installer tests use fake files and always run. Tests that need a checked-out
submodule, a conda env or the real model files skip when those are absent.
"""
import configparser
import hashlib
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from lidar_gt import model_zoo
from lidar_gt.model_zoo import ModelFile, check, install, sha256
from lidar_gt.util.config import ExportCfg, MCTrackCfg, MS3DCfg, PipelineCfg

ROOT = Path(__file__).resolve().parents[2]
LG = ROOT / "LIDAR_Groundtruth"
TP = LG / "third_party"
PROD_CFGS = sorted((LG / "configs").glob("z*/z*_ms3d.yaml"))

SUBMODULES = {                                   # path -> url
    "LIDAR_Groundtruth/third_party/MS3D": "https://github.com/Epic-Eric/MS3D.git",
    "LIDAR_Groundtruth/third_party/MCTrack": "https://github.com/Epic-Eric/MCTrack.git",
    "LIDAR_Groundtruth/third_party/pyboreas": "https://github.com/utiasASRL/pyboreas.git",
    "LIDAR_Groundtruth/third_party/ct_track": "https://github.com/utiasASRL/ct_track.git",
}


def _checked_out(name: str) -> bool:
    return (TP / name / ".git").exists()


def needs(name: str):
    return pytest.mark.skipif(not _checked_out(name), reason=f"submodule {name} not checked out")


# ---- model_zoo installer (fake files) ---------------------------------------
@pytest.fixture
def zoo(tmp_path):
    """A fake author folder, an empty MS3D root, and a 3-file manifest (2 Waymo, 1 fine-tuned)."""
    src, root = tmp_path / "waymo", tmp_path / "MS3D"
    (src / "cfgs").mkdir(parents=True)
    root.mkdir()
    blobs = {"cfgs/a_uda.yaml": b"anchor cfg", "a_uda.pth": b"anchor weights", "ft": b"fine-tuned"}
    for rel in ("cfgs/a_uda.yaml", "a_uda.pth"):
        (src / rel).write_bytes(blobs[rel])
    h = {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()}
    files = [ModelFile("model_zoo/w/cfgs/a_4f.yaml", h["cfgs/a_uda.yaml"], "cfgs/a_uda.yaml"),
             ModelFile("model_zoo/w/a_4f.pth", h["a_uda.pth"], "a_uda.pth"),
             ModelFile("output/ft/checkpoint_epoch_10.pth", h["ft"], None)]
    return src, root, files, blobs


def _placed(root: Path):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if not p.is_dir())


def test_install_copies_under_pipeline_names(zoo):
    src, root, files, blobs = zoo
    written = install(str(src), str(root), files)
    assert len(written) == 2
    assert _placed(root) == ["model_zoo/w/a_4f.pth", "model_zoo/w/cfgs/a_4f.yaml"]
    assert (root / "model_zoo/w/a_4f.pth").read_bytes() == blobs["a_uda.pth"]
    # the fine-tuned checkpoint is never installed from the author's folder, only reported
    assert check(str(root), files) == [
        "missing: output/ft/checkpoint_epoch_10.pth  (our fine-tuned checkpoints)"]


def test_install_then_complete_check_is_clean(zoo):
    src, root, files, blobs = zoo
    install(str(src), str(root), files)
    ft = root / files[2].dest
    ft.parent.mkdir(parents=True)
    ft.write_bytes(blobs["ft"])
    assert check(str(root), files) == []


def test_install_is_idempotent(zoo):
    src, root, files, _ = zoo
    install(str(src), str(root), files)
    before = {p: (root / p).stat().st_mtime_ns for p in _placed(root)}
    assert install(str(src), str(root), files) == []          # nothing rewritten
    assert before == {p: (root / p).stat().st_mtime_ns for p in _placed(root)}


def test_install_missing_source_installs_nothing(zoo):
    src, root, files, _ = zoo
    (src / "a_uda.pth").unlink()
    with pytest.raises(ValueError, match="source missing"):
        install(str(src), str(root), files)
    assert _placed(root) == []                                # the valid yaml was not placed either


@pytest.mark.parametrize("corrupt", [
    lambda b: b[:-1],                       # truncated download
    lambda b: b"",                          # empty file
    lambda b: b[:-1] + bytes([b[-1] ^ 1]),  # one flipped bit
    lambda b: b + b"\n",                    # trailing byte added
])
def test_install_corrupt_source_installs_nothing(zoo, corrupt):
    src, root, files, blobs = zoo
    (src / "a_uda.pth").write_bytes(corrupt(blobs["a_uda.pth"]))
    with pytest.raises(ValueError, match="source wrong checksum"):
        install(str(src), str(root), files)
    assert _placed(root) == []


def test_install_rejects_swapped_source_files(zoo):
    """Two real files under each other's names must not pass on existence alone."""
    src, root, files, blobs = zoo
    (src / "a_uda.pth").write_bytes(blobs["cfgs/a_uda.yaml"])
    (src / "cfgs/a_uda.yaml").write_bytes(blobs["a_uda.pth"])
    with pytest.raises(ValueError) as e:
        install(str(src), str(root), files)
    assert str(e.value).count("source wrong checksum") == 2
    assert _placed(root) == []


def test_install_never_overwrites_different_content(zoo):
    src, root, files, _ = zoo
    dst = root / files[1].dest
    dst.parent.mkdir(parents=True)
    dst.write_bytes(b"someone else's weights")
    with pytest.raises(ValueError, match="refusing to overwrite"):
        install(str(src), str(root), files)
    assert dst.read_bytes() == b"someone else's weights"
    assert _placed(root) == ["model_zoo/w/a_4f.pth"]          # and the yaml was not placed


def test_install_refuses_dangling_symlink_destination(zoo):
    src, root, files, _ = zoo
    dst = root / files[1].dest
    dst.parent.mkdir(parents=True)
    dst.symlink_to(root / "does_not_exist.pth")
    with pytest.raises(ValueError, match="refusing to overwrite"):
        install(str(src), str(root), files)
    assert dst.is_symlink()                                   # link left as it was
    assert check(str(root), files)[0].startswith("missing: model_zoo/w/cfgs/a_4f.yaml")


def test_install_accepts_symlink_to_correct_content(zoo, tmp_path):
    """The layout on the authors' machine: model_zoo/*.pth are symlinks into weights/."""
    src, root, files, blobs = zoo
    store = tmp_path / "weights.pth"
    store.write_bytes(blobs["a_uda.pth"])
    dst = root / files[1].dest
    dst.parent.mkdir(parents=True)
    dst.symlink_to(store)
    assert install(str(src), str(root), files) == [str(root / files[0].dest)]
    assert dst.is_symlink()


@pytest.mark.parametrize("bad", ["a_file", "nowhere", "parent"])
def test_install_rejects_wrong_source_dir(zoo, tmp_path, bad):
    src, root, files, _ = zoo
    (tmp_path / "a_file").write_text("x")
    arg = {"a_file": tmp_path / "a_file", "nowhere": tmp_path / "nowhere",
           "parent": tmp_path}[bad]                           # parent = one level too high
    with pytest.raises((FileNotFoundError, ValueError)):
        install(str(arg), str(root), files)
    assert _placed(root) == []


def test_install_requires_ms3d_checkout(zoo, tmp_path):
    src, _, files, _ = zoo
    with pytest.raises(FileNotFoundError, match="submodule"):
        install(str(src), str(tmp_path / "no_ms3d"), files)
    assert not (tmp_path / "no_ms3d").exists()


def test_check_catches_swapped_and_non_file_destinations(zoo):
    src, root, files, blobs = zoo
    install(str(src), str(root), files)
    (root / files[1].dest).write_bytes(blobs["cfgs/a_uda.yaml"])   # wrong model under the right name
    (root / files[2].dest).mkdir(parents=True)                     # a directory where a file belongs
    assert check(str(root), files) == [
        "wrong checksum: model_zoo/w/a_4f.pth  (the MS3D author's Waymo models)",
        "missing: output/ft/checkpoint_epoch_10.pth  (our fine-tuned checkpoints)"]


def test_cli_exit_codes(zoo, monkeypatch, capsys):
    src, root, files, blobs = zoo
    monkeypatch.setattr(model_zoo, "FILES", files)
    assert model_zoo.main(["--ms3d-root", str(root), "check"]) == 1
    assert model_zoo.main(["--ms3d-root", str(root), "install", str(src / "cfgs")]) == 1   # wrong folder
    assert _placed(root) == []
    assert model_zoo.main(["--ms3d-root", str(root), "install", str(src)]) == 1  # fine-tuned still missing
    ft = root / files[2].dest
    ft.parent.mkdir(parents=True)
    ft.write_bytes(blobs["ft"])
    assert model_zoo.main(["--ms3d-root", str(root), "check"]) == 0
    assert "all 3 model files" in capsys.readouterr().out


# ---- manifest <-> configs ---------------------------------------------------
def test_manifest_is_well_formed():
    dests = [f.dest for f in model_zoo.FILES]
    hashes = [f.sha256 for f in model_zoo.FILES]
    assert len(set(dests)) == len(dests) == 6
    assert len(set(hashes)) == 6 and all(len(h) == 64 and int(h, 16) >= 0 for h in hashes)
    assert not any(Path(d).is_absolute() or ".." in Path(d).parts for d in dests)
    sources = [f.source for f in model_zoo.FILES if f.source]
    assert len(set(sources)) == len(sources) == 4


def test_manifest_matches_what_the_pipeline_loads():
    """Every head cfg/ckpt a production config names, and the fine-tune init weights,
    must be in the manifest — and the manifest must list nothing else."""
    assert len(PROD_CFGS) == 3
    used = set()
    for path in PROD_CFGS:
        for cfg in PipelineCfg.all_from_yaml(str(path)):
            assert cfg.ms3d.root == MS3DCfg().root
            for h in cfg.detect.heads:
                used |= {h.cfg, h.ckpt}
    src = (LG / "src/lidar_gt/finetune.py").read_text()
    for head in ("anchorhead", "centerhead"):
        pre = f"model_zoo/waymo_pretrained/waymo_pv_rcnn_plusplus_resnet_{head}_4f_xyzt_allcls.pth"
        assert pre.replace(head, "{head}") in src
        used.add(pre)
    assert used == {f.dest for f in model_zoo.FILES}


@pytest.mark.parametrize("head", ["anchorhead", "centerhead"])
def test_finetune_defaults_reproduce_the_checkpoints_the_pipeline_loads(head, monkeypatch, tmp_path):
    """`finetune train --head X` with no other flags must use a head cfg that is
    snapshotted in configs/finetune and write to the ckpt path the configs load."""
    from lidar_gt import finetune
    seen = {}
    monkeypatch.setattr(finetune.subprocess, "run",
                        lambda cmd, **kw: seen.update(cmd=cmd) or subprocess.CompletedProcess(cmd, 0))
    monkeypatch.setattr(sys, "argv", ["finetune", "train", "--head", head, "--ms3d-root", str(tmp_path)])
    finetune.main()
    cmd = seen["cmd"]
    cfg, tag = cmd[cmd.index("--cfg_file") + 1], cmd[cmd.index("--extra_tag") + 1]
    assert (LG / "configs/finetune" / Path(cfg).name).is_file()
    assert cfg.startswith("cfgs/target_custom/")
    ckpt = f"output/target_custom/{Path(cfg).stem}/{tag}/ckpt/checkpoint_epoch_10.pth"
    assert ckpt in {f.dest for f in model_zoo.FILES}
    assert cmd[cmd.index("--pretrained_model") + 1].endswith(
        f"model_zoo/waymo_pretrained/waymo_pv_rcnn_plusplus_resnet_{head}_4f_xyzt_allcls.pth")


@pytest.mark.skipif(not (TP / "MS3D" / "model_zoo").is_dir(), reason="model files not installed")
def test_installed_model_files_verify():
    assert check(str(TP / "MS3D")) == []


def test_sha256_matches_hashlib(tmp_path):
    p = tmp_path / "big"
    data = os.urandom((1 << 20) * 2 + 17)                     # crosses the chunk boundary
    p.write_bytes(data)
    assert sha256(p) == hashlib.sha256(data).hexdigest()


# ---- submodules -------------------------------------------------------------
def _gitmodules() -> dict:
    cp = configparser.ConfigParser()
    cp.read(ROOT / ".gitmodules")
    return {cp[s]["path"]: cp[s]["url"] for s in cp.sections()}


def test_gitmodules_declares_the_vendored_repos():
    ours = {p: u for p, u in _gitmodules().items() if p.startswith("LIDAR_Groundtruth/")}
    assert ours == SUBMODULES


def test_config_default_roots_are_submodules():
    assert {MS3DCfg().root, MCTrackCfg().root, ExportCfg().ct_track_root} <= set(SUBMODULES)
    for path in PROD_CFGS:
        cfg = PipelineCfg.all_from_yaml(str(path))[0]
        assert {cfg.ms3d.root, cfg.mctrack.root, cfg.export.ct_track_root} <= set(SUBMODULES)


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="not a git checkout")
def test_submodules_are_recorded_and_not_drifted():
    """Each path is a gitlink in the index, and a checked-out submodule sits on
    exactly the recorded commit (a '+' from `git submodule status` = drifted)."""
    ls = subprocess.run(["git", "ls-files", "-s", "--", *SUBMODULES], cwd=ROOT,
                        capture_output=True, text=True, check=True).stdout.splitlines()
    assert sorted(l.split("\t")[1] for l in ls) == sorted(SUBMODULES)
    assert all(l.startswith("160000 ") for l in ls)
    st = subprocess.run(["git", "submodule", "status"], cwd=ROOT,
                        capture_output=True, text=True, check=True).stdout.splitlines()
    st = [l for l in st if l[1:].split()[1] in SUBMODULES]
    assert len(st) == len(SUBMODULES)
    assert [l for l in st if l[0] in "+U"] == []


@pytest.mark.parametrize("name", ["MS3D", "MCTrack"])
def test_forks_carry_no_machine_specific_paths(name):
    if not _checked_out(name):
        pytest.skip(f"submodule {name} not checked out")
    r = subprocess.run(["git", "grep", "-I", "-l", "-e", "/home/exi", "-e", "/raid/exi"],
                       cwd=TP / name, capture_output=True, text=True)
    assert r.returncode == 1 and r.stdout == "", r.stdout     # rc 1 = no match


@needs("MS3D")
def test_ms3d_working_tree_matches_the_pinned_commit():
    """A modified tracked file means this machine runs code a fresh clone would not get."""
    r = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                       cwd=TP / "MS3D", capture_output=True, text=True, check=True)
    assert r.stdout == ""


@needs("MCTrack")
def test_mctrack_working_tree_matches_the_pinned_commit():
    r = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                       cwd=TP / "MCTrack", capture_output=True, text=True, check=True)
    assert r.stdout == ""


# ---- MS3D fork: the changes the pipeline depends on -------------------------
@needs("MS3D")
def test_ms3d_dataset_cfgs_resolve_from_the_checkout():
    src = (TP / "MS3D/pcdet/utils/compatibility_utils.py").read_text()
    assert "load_yaml('/" not in src                          # no absolute path (upstream: /MS3D/...)
    assert src.count("load_yaml(dataset_cfg_dir / ") == 5
    d = TP / "MS3D/tools/cfgs/dataset_configs"
    for n in ("nuscenes_dataset_da", "waymo_dataset_multiframe_da", "kitti_raw_dataset_da",
              "lyft_dataset_da", "custom_dataset_da"):
        assert f"dataset_cfg_dir / '{n}.yaml'" in src and (d / f"{n}.yaml").is_file()


@needs("MS3D")
def test_shift_coor_and_range_agree_between_ms3d_and_pipeline():
    """Detection reads SHIFT_COOR / POINT_CLOUD_RANGE from MS3D's custom_dataset_da.yaml;
    fusion reads them from the dataset config lidar_gt generates. They must agree."""
    from lidar_gt.dataset import _DATASET_CFG
    ms3d = yaml.safe_load(open(TP / "MS3D/tools/cfgs/dataset_configs/custom_dataset_da.yaml"))
    assert ms3d["SHIFT_COOR"][:2] == [0.0, 0.0]
    for path in PROD_CFGS:
        for cfg in PipelineCfg.all_from_yaml(str(path)):
            shift = cfg.fusion["shift_coor"]
            assert ms3d["SHIFT_COOR"][2] == shift == 2.05
            ours = yaml.safe_load(_DATASET_CFG.format(data_path="x", shift_coor=shift))
            assert ours["SHIFT_COOR"] == ms3d["SHIFT_COOR"]
            assert ours["POINT_CLOUD_RANGE"] == ms3d["POINT_CLOUD_RANGE"]
            assert cfg.export.crop_range_m == ms3d["POINT_CLOUD_RANGE"][3]


@needs("MS3D")
def test_ms3d_fork_has_finetune_hooks():
    """`lidar_gt.finetune` passes --val_loss and relies on USE_GT_LABELS; upstream has neither."""
    assert "'--val_loss'" in (TP / "MS3D/tools/train.py").read_text()
    assert "val_loader" in (TP / "MS3D/tools/train_utils/train_utils.py").read_text()
    ds = (TP / "MS3D/pcdet/datasets/custom/custom_dataset.py").read_text()
    assert "USE_GT_LABELS" in ds and "raise NotImplementedError" not in ds.split("def evaluation")[1].split("def ")[0]
    for f in sorted((LG / "configs/finetune").glob("*_dataset.yaml")):
        assert yaml.safe_load(open(f)).get("USE_GT_LABELS") is True


@needs("MS3D")
def test_ms3d_kbf_survives_a_frame_with_no_detections():
    """Upstream raises IndexError here (index 9 out of bounds); the fork skips the frame."""
    bfu = pytest.importorskip("pcdet.utils.box_fusion_utils")
    assert (TP / "MS3D").resolve() in Path(bfu.__file__).resolve().parents      # the submodule, not another install
    empty = {"frame_id": "100", "score": np.zeros(0), "boxes_lidar": np.zeros((0, 7)), "name": np.array([])}
    box = np.array([[10.0, 2.0, 1.0, 4.5, 2.0, 1.6, 0.1]])
    full = {"frame_id": "200", "score": np.array([0.9]), "boxes_lidar": box, "name": np.array(["Vehicle"])}
    annos = {"a": [empty, full], "b": [empty, full], "det_cls_weights": {"a": [1, 1, 1], "b": [1, 1, 1]}}
    kbf = {c: {"neg_th": 0.3, "discard": 1, "radius": 0.5, "nms": 0.1} for c in bfu.SUPERCATEGORIES}
    ps = bfu.get_initial_pseudo_labels(bfu.get_detection_sets(annos), kbf)
    assert ps["100"]["gt_boxes"].shape == (0, 9)
    assert ps["200"]["gt_boxes"].shape == (1, 9)              # the non-empty frame still fuses
    assert np.allclose(ps["200"]["gt_boxes"][0, :7], box[0], atol=1e-4)


# ---- MCTrack fork -----------------------------------------------------------
_MCTRACK_GAP = textwrap.dedent("""
    import sys, types
    import numpy as np
    from tracker.trajectory import Trajectory

    def bbox(frame, fake, xyz):
        return types.SimpleNamespace(frame_id=frame, is_fake=fake, det_score=0.0 if fake else 0.8,
                                     is_interpolation=False,
                                     global_xyz_lwh_yaw_fusion=np.array(xyz + [4, 2, 1.5, 0.0], float))

    def track(boxes, first):
        t = Trajectory.__new__(Trajectory)
        t.bboxes, t.is_output = boxes, True
        t.first_updated_frame, t.last_updated_frame = first, boxes[-1].frame_id
        return t

    # leading gap: the track's first boxes are fake, so there is no earlier box to interpolate from
    lead = track([bbox(0, True, [0, 0, 0]), bbox(1, True, [0, 0, 0]), bbox(2, False, [2, 0, 0])], 0)
    lead.filtering()
    assert [b.is_interpolation for b in lead.bboxes] == [True, True, False]

    # interior gap: interpolation between the two real boxes must still happen
    mid = track([bbox(0, False, [0, 0, 0]), bbox(1, True, [9, 9, 9]), bbox(2, True, [9, 9, 9]),
                 bbox(3, False, [3, 0, 0])], 0)
    mid.filtering()
    xs = [round(float(b.global_xyz_lwh_yaw_fusion[0]), 6) for b in mid.bboxes]
    assert xs[1:3] == [1.0, 2.0] and xs[3] == 3.0, xs
    print("OK")
""")


@needs("MCTrack")
def test_mctrack_filtering_handles_a_leading_gap():
    """Upstream raises TypeError (NoneType arithmetic) on a track that starts with
    interpolated boxes; the fork skips it without touching interior-gap interpolation."""
    r = subprocess.run([sys.executable, "-c", _MCTRACK_GAP], cwd=TP / "MCTrack",
                       capture_output=True, text=True)
    if "ModuleNotFoundError" in r.stderr:
        pytest.skip("MCTrack dependencies not importable in this env")
    assert r.returncode == 0 and r.stdout.strip() == "OK", r.stderr[-800:]


# ---- ct_track / pyboreas ----------------------------------------------------
@needs("ct_track")
def test_ct_track_thresholds_are_the_ones_the_pipeline_documents():
    """The pipeline's two score cutoffs live in ct_track's own config; a different
    pin (min_load_score was 0.8 before b0b186b) would silently change the labels."""
    cfg = TP / "ct_track/src/ct_track/config"
    assert yaml.safe_load(open(cfg / "mctrack.yaml"))["min_load_score"] == 0.5
    assert yaml.safe_load(open(cfg / "optimization.yaml"))["refine_score"]["min_refined_score"] == 0.8


@needs("pyboreas")
def test_pyboreas_is_imported_from_the_submodule():
    import pyboreas
    assert (TP / "pyboreas").resolve() in Path(pyboreas.__file__).resolve().parents
