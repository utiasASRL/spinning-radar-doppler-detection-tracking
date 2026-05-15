"""Build, fuse, and render 4 diagnostic ensembles (1 video each).

| Video | Frames    | 3rd source (besides Lyft + nuScenes VoxelRCNN constant) | Paths |
|-------|-----------|---------------------------------------------------------|-------|
| v1    | 0-200     | Waymo PV-RCNN++                                         | 36    |
| v2    | 200-400   | Waymo VoxelRCNN                                         | 36    |
| v3    | 200-400   | Waymo PV-RCNN++                                         | 36    |
| v4    | 200-400   | PointPillars-Waymo (TTA pkls under external_dets/...)   | 30    |

All ensemble weights are 1,1,1 — pure ablation of "what does adding source X do."

Each experiment is materialized under:
    third_party/MS3D/tools/cfgs/target_custom/label_generation/round1/experiments/<exp_name>/

Stages: build (write ensemble_detections.txt + ps_config.yaml)
        fuse  (ensemble_kbf -> generate_tracks x3 -> temporal_refinement)
        render (load final_ps_dict.pkl, render BEV/projection/video to out_root/<model>)

Fusions are CPU-bound so we kick them off in parallel via subprocess.Popen.
Rendering is GPU-bound (matplotlib + cv2 only — no GPU), still done sequentially
for simplicity.
"""
from __future__ import annotations

import pickle
import subprocess
import sys
import time
from pathlib import Path

MS3D_ROOT = Path("/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D")
MS3D_PY = "/home/exi/miniconda3/envs/ms3d/bin/python"
OUTPUT_ROOT = MS3D_ROOT / "output" / "model_zoo"
PP_TTA_DIR_F0 = Path("/raid/exi/ms3d_workdir/external_dets/pp_waymo_tta")
PP_TTA_DIR_F200 = Path("/raid/exi/ms3d_workdir/external_dets/pp_waymo_tta_f200")
ROUND1_CFG = MS3D_ROOT / "tools" / "cfgs" / "target_custom" / "label_generation" / "round1"
BASE_PS_CONFIG = ROUND1_CFG / "cfgs" / "ps_config.yaml"
DATA_CFG_F0 = MS3D_ROOT / "tools" / "cfgs" / "dataset_configs" / "custom_dataset_da.yaml"
DATA_CFG_F200 = MS3D_ROOT / "tools" / "cfgs" / "dataset_configs" / "custom_dataset_da_f200.yaml"

SEQ_ROOT = "/raid/exi/boreas-2024-12-04-11-45"


# Each video definition. include_lyft + include_nuscenes are always True.
VIDEOS = {
    "v1_pvrcnn_f0_200": {
        "frame_range": (0, 200),
        "sources": ("lyft", "nuscenes", "waymo_pvrcnn"),
        "include_pp": False,
        "model_alias": "ms3d_v1",   # registry name used for output dirs
    },
    "v2_voxelrcnn_f200_400": {
        "frame_range": (200, 400),
        "sources": ("lyft", "nuscenes", "waymo"),
        "include_pp": False,
        "model_alias": "ms3d_v2",
    },
    "v3_pvrcnn_f200_400": {
        "frame_range": (200, 400),
        "sources": ("lyft", "nuscenes", "waymo_pvrcnn"),
        "include_pp": False,
        "model_alias": "ms3d_v3",
    },
    "v4_pp_f200_400": {
        "frame_range": (200, 400),
        "sources": ("lyft", "nuscenes"),
        "include_pp": True,
        "model_alias": "ms3d_v4",
    },
}

# Map "source" -> filter on the result.pkl path.
SOURCE_DIRS = {
    "lyft": "lyft_pretrained",
    "nuscenes": "nuscenes_pretrained",
    "waymo": "waymo_pretrained",          # VoxelRCNN under waymo_pretrained, distinguished by model dir
    "waymo_pvrcnn": "waymo_pretrained",   # PV-RCNN++ under same dir
}
# Distinguish Waymo VoxelRCNN vs PV-RCNN++ by model dir substring.
WAYMO_MODEL_FILTER = {
    "waymo": "voxel_rcnn",
    "waymo_pvrcnn": "pv_rcnn_plusplus_resnet",
}


def result_pkls_for(source: str, frame_range) -> list:
    """Glob the 12 (or 6 per detector) result.pkls for one source on the given frame range."""
    src_dir = SOURCE_DIRS[source]
    eval_tag_suffix = "_f200" if frame_range[0] == 200 else ""
    pkls = sorted((OUTPUT_ROOT / src_dir).glob(
        f"cfgs/*/default/eval/*/val/*{eval_tag_suffix}/result.pkl"))
    # For f0_200 we must EXCLUDE any *_f200 dirs (the glob `*` matches both).
    if eval_tag_suffix == "":
        pkls = [p for p in pkls if "_f200" not in p.parent.name]
    else:
        pkls = [p for p in pkls if p.parent.name.endswith("_f200")]
    # Drop smoketest artifacts.
    pkls = [p for p in pkls if "smoketest" not in str(p)]
    # Filter waymo VoxelRCNN vs PV-RCNN++ by model dir.
    if source in WAYMO_MODEL_FILTER:
        keyword = WAYMO_MODEL_FILTER[source]
        if source == "waymo":
            pkls = [p for p in pkls if "voxel_rcnn" in str(p) and "pv_rcnn_plusplus" not in str(p)]
        else:
            pkls = [p for p in pkls if "pv_rcnn_plusplus_resnet" in str(p)]
    return pkls


def pp_pkls_for(frame_range) -> list:
    pp_dir = PP_TTA_DIR_F200 if frame_range[0] == 200 else PP_TTA_DIR_F0
    return sorted(pp_dir.glob("*.pkl"))


def build_video(name: str, cfg: dict) -> Path:
    """Materialize experiments/<name>/{cfgs/ensemble_detections.txt, cfgs/ps_config.yaml, ps_labels/}."""
    exp_dir = ROUND1_CFG / "experiments" / name
    cfg_dir = exp_dir / "cfgs"
    ps_labels = exp_dir / "ps_labels"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    ps_labels.mkdir(parents=True, exist_ok=True)

    lines = []
    for src in cfg["sources"]:
        for p in result_pkls_for(src, cfg["frame_range"]):
            lines.append(f"{p},1,1,1")
    if cfg["include_pp"]:
        for p in pp_pkls_for(cfg["frame_range"]):
            lines.append(f"{p},1,1,1")

    ens_txt = cfg_dir / "ensemble_detections.txt"
    ens_txt.write_text("\n".join(lines) + "\n")

    # Repoint ps_config: DETS_TXT, SAVE_DIR, DATA_CONFIG_PATH
    ps_cfg = cfg_dir / "ps_config.yaml"
    data_cfg = DATA_CFG_F200 if cfg["frame_range"][0] == 200 else DATA_CFG_F0
    out = []
    for ln in BASE_PS_CONFIG.read_text().splitlines():
        if ln.startswith("DETS_TXT:"):
            out.append(f"DETS_TXT: {ens_txt}")
        elif ln.startswith("SAVE_DIR:"):
            out.append(f"SAVE_DIR: {ps_labels}")
        elif ln.startswith("DATA_CONFIG_PATH:"):
            out.append(f"DATA_CONFIG_PATH: {data_cfg}")
        else:
            out.append(ln)
    ps_cfg.write_text("\n".join(out) + "\n")
    print(f"[{name}] {len(lines)} voting paths -> {ens_txt}")
    print(f"[{name}] ps_config DATA_CONFIG_PATH -> {data_cfg.name}")
    return ps_cfg


def fuse_video(name: str, ps_cfg: Path):
    cwd = MS3D_ROOT / "tools"
    log = (ps_cfg.parent.parent / "fuse.log").open("w")
    procs = []
    # Sequential within one video — but caller may launch multiple videos in parallel.
    for args in (
        ["ensemble_kbf.py", "--ps_cfg", str(ps_cfg)],
        ["generate_tracks.py", "--ps_cfg", str(ps_cfg), "--cls_id", "1"],
        ["generate_tracks.py", "--ps_cfg", str(ps_cfg), "--cls_id", "1", "--static_veh"],
        ["generate_tracks.py", "--ps_cfg", str(ps_cfg), "--cls_id", "2"],
        ["temporal_refinement.py", "--ps_cfg", str(ps_cfg)],
    ):
        subprocess.run([MS3D_PY, *args], cwd=cwd, check=True, stdout=log, stderr=subprocess.STDOUT)
    log.close()
    print(f"[{name}] fusion complete")


def render_video(name: str, cfg: dict, score_thr: float = 0.5):
    from lidar_gt.datasets.boreas import BoreasSequence
    from lidar_gt.detectors.ms3d_plus import MS3DPlusDetector
    from lidar_gt.detectors.registry import get as registry_get
    from lidar_gt.pipeline.run import stage_detect, stage_render, stage_video

    exp_dir = ROUND1_CFG / "experiments" / name
    final_pkl = exp_dir / "ps_labels" / "final_ps_dict.pkl"
    if not final_pkl.is_file():
        print(f"[{name}] no final_ps_dict.pkl — skip render")
        return
    with open(final_pkl, "rb") as f:
        n_pkl_frames = len(pickle.load(f))
    start, end = cfg["frame_range"]
    n_render = min(end - start, n_pkl_frames)

    model_alias = cfg["model_alias"]
    seq = BoreasSequence(SEQ_ROOT)
    out_root = Path(SEQ_ROOT) / "eric_viz_out"
    # f200-range videos use the boreas_f200 workdir (poses + seq.pkl cover
    # frames 200-399). The default 'boreas' workdir only covers 0-199, so
    # without this override the track-id bridge fails to match any frame.
    workdir_dataset = "boreas_f200" if cfg["frame_range"][0] == 200 else "boreas"
    detector = MS3DPlusDetector(
        spec=registry_get(model_alias),
        ms3d_root=MS3D_ROOT,
        workdir_root="/raid/exi/ms3d_workdir",
        dataset_name=workdir_dataset,
        final_pkl_override=final_pkl,
    )
    detector.name = model_alias
    stage_detect(seq, detector, out_root, score_thr=score_thr,
                 max_frames=n_render, start_frame=start)
    stage_render(seq, model_alias, out_root, score_thr=score_thr,
                 max_frames=n_render, start_frame=start)
    stage_video(out_root, model_alias)
    print(f"[{name}] rendered frames [{start},{start+n_render}) -> {out_root / model_alias}")


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["build", "fuse", "render", "all"], default="all")
    p.add_argument("--name", default=None, help="single video name")
    p.add_argument("--score-thr", type=float, default=0.5)
    p.add_argument("--fuse-parallel", action="store_true",
                   help="launch all fusions concurrently (each spawns 5 sequential subprocs)")
    args = p.parse_args()

    videos = VIDEOS if args.name is None else {args.name: VIDEOS[args.name]}

    # Build
    ps_cfgs = {}
    if args.stage in ("build", "all"):
        for name, cfg in videos.items():
            ps_cfgs[name] = build_video(name, cfg)

    # Fuse
    if args.stage in ("fuse", "all"):
        if not ps_cfgs:
            for name in videos:
                ps_cfgs[name] = ROUND1_CFG / "experiments" / name / "cfgs" / "ps_config.yaml"
        if args.fuse_parallel and len(videos) > 1:
            # Each video runs sequentially internally, but videos run in parallel.
            procs = {}
            for name in videos:
                p = subprocess.Popen(
                    [sys.executable, __file__, "--stage", "fuse", "--name", name],
                    cwd=Path(__file__).resolve().parent.parent.parent,
                )
                procs[name] = p
            failed = []
            for name, p in procs.items():
                rc = p.wait()
                if rc != 0:
                    failed.append((name, rc))
            if failed:
                print(f"[run_4_videos] fusion failures: {failed}")
                return 1
        else:
            for name in videos:
                fuse_video(name, ps_cfgs[name])

    # Render
    if args.stage in ("render", "all"):
        for name, cfg in videos.items():
            render_video(name, cfg, score_thr=args.score_thr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
