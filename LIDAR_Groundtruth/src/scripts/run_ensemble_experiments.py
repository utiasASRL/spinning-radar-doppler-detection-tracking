"""3-way ensemble ablation for MS3D++ on Boreas.

All detector result.pkls already exist on disk; each experiment only differs in
the ensemble_detections.txt (which sources + what weights). So each experiment
is just: write ensemble list -> write ps_config -> fuse -> render.

Experiments:
  expA : 7 detectors (6 VoxelRCNN + PP-Waymo).  Weights Waymo=3, Lyft=2, nuScenes=1, PP=3
  expB : 7 detectors.                            Weights all 1
  expC : 6 detectors (VoxelRCNN only, no PP).    Weights all 1
(The already-completed run "ms3d_plus" is the 4th cell: 6 detectors, weighted 3/2/1.)

Fusions are CPU-bound (KDE + SimpleTrack), so all 3 run in parallel. Rendering
reuses our pipeline's stage_render/stage_video against each experiment's
final_ps_dict.pkl via MS3DPlusDetector(final_pkl_override=...).
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

MS3D_ROOT = Path("/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D")
MS3D_PY = "/home/exi/miniconda3/envs/ms3d/bin/python"
OUTPUT_ROOT = MS3D_ROOT / "output" / "model_zoo"
PP_TTA_DIR = Path("/raid/exi/ms3d_workdir/external_dets/pp_waymo_tta")
ROUND1_CFG = MS3D_ROOT / "tools" / "cfgs" / "target_custom" / "label_generation" / "round1"
BASE_PS_CONFIG = ROUND1_CFG / "cfgs" / "ps_config.yaml"

SOURCE_WEIGHTS_WEIGHTED = {"waymo_pretrained": 3, "lyft_pretrained": 2, "nuscenes_pretrained": 1}
PP_WEIGHT_WEIGHTED = 3


def voxel_rcnn_pkls():
    pkls = sorted(OUTPUT_ROOT.glob("*/cfgs/*/default/eval/*/val/*/result.pkl"))
    return [p for p in pkls if "smoketest" not in str(p)]


def pp_pkls():
    return sorted(PP_TTA_DIR.glob("*.pkl"))


def source_of(p: Path) -> str:
    parts = p.parts
    return parts[parts.index("model_zoo") + 1]


def build_experiment(name: str, include_pp: bool, weighted: bool,
                     exclude_sources: tuple = ()) -> Path:
    """Create experiments/<name>/{cfgs/ensemble_detections.txt, cfgs/ps_config.yaml, ps_labels/}.
    Returns the ps_config.yaml path.

    exclude_sources: VoxelRCNN source dirs to drop entirely (e.g. ('waymo_pretrained',)).
    """
    exp_dir = ROUND1_CFG / "experiments" / name
    cfg_dir = exp_dir / "cfgs"
    ps_labels = exp_dir / "ps_labels"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    ps_labels.mkdir(parents=True, exist_ok=True)

    # --- ensemble_detections.txt ---
    lines = []
    for p in voxel_rcnn_pkls():
        src = source_of(p)
        if src in exclude_sources:
            continue
        w = SOURCE_WEIGHTS_WEIGHTED[src] if weighted else 1
        lines.append(f"{p},{w},{w},{w}")
    if include_pp:
        w = PP_WEIGHT_WEIGHTED if weighted else 1
        for p in pp_pkls():
            lines.append(f"{p},{w},{w},{w}")
    ens_txt = cfg_dir / "ensemble_detections.txt"
    ens_txt.write_text("\n".join(lines) + "\n")

    # --- ps_config.yaml: copy base, repoint DETS_TXT / SAVE_DIR / DATA_CONFIG_PATH ---
    ps_cfg = cfg_dir / "ps_config.yaml"
    out = []
    for ln in BASE_PS_CONFIG.read_text().splitlines():
        if ln.startswith("DETS_TXT:"):
            out.append(f"DETS_TXT: {ens_txt}")
        elif ln.startswith("SAVE_DIR:"):
            out.append(f"SAVE_DIR: {ps_labels}")
        else:
            out.append(ln)
    ps_cfg.write_text("\n".join(out) + "\n")
    print(f"[{name}] {len(lines)} voting paths -> {ens_txt}")
    return ps_cfg


def fuse(name: str, ps_cfg: Path):
    """Run the 4-stage MS3D++ fusion for one experiment. Blocking."""
    cwd = MS3D_ROOT / "tools"
    log = (ps_cfg.parent.parent / "fuse.log").open("w")
    def run(args):
        subprocess.run([MS3D_PY, *args], cwd=cwd, check=True, stdout=log, stderr=subprocess.STDOUT)
    run(["ensemble_kbf.py", "--ps_cfg", str(ps_cfg)])
    run(["generate_tracks.py", "--ps_cfg", str(ps_cfg), "--cls_id", "1"])
    run(["generate_tracks.py", "--ps_cfg", str(ps_cfg), "--cls_id", "1", "--static_veh"])
    run(["generate_tracks.py", "--ps_cfg", str(ps_cfg), "--cls_id", "2"])
    run(["temporal_refinement.py", "--ps_cfg", str(ps_cfg)])
    log.close()
    print(f"[{name}] fusion complete")


def render(name: str, seq_root: str, score_thr: float = 0.5, max_frames: int = 200):
    """Render an experiment's pseudo-labels to eric_viz_out/ms3d_<name>/."""
    import pickle
    from lidar_gt.datasets.boreas import BoreasSequence
    from lidar_gt.detectors.ms3d_plus import MS3DPlusDetector
    from lidar_gt.detectors.registry import get as registry_get
    from lidar_gt.pipeline.run import stage_detect, stage_render, stage_video

    exp_dir = ROUND1_CFG / "experiments" / name
    final_pkl = exp_dir / "ps_labels" / "final_ps_dict.pkl"
    if not final_pkl.is_file():
        print(f"[{name}] no final_ps_dict.pkl — skip render")
        return
    # The pseudo-labels only cover the frames we adapted; cap rendering to those.
    with open(final_pkl, "rb") as f:
        n_pkl_frames = len(pickle.load(f))
    n = min(max_frames, n_pkl_frames)
    model_name = f"ms3d_{name}"  # registry has ms3d_expA/B/C aliases
    seq = BoreasSequence(seq_root)
    out_root = Path(seq_root) / "eric_viz_out"
    detector = MS3DPlusDetector(
        spec=registry_get(model_name),
        ms3d_root=MS3D_ROOT,
        workdir_root="/raid/exi/ms3d_workdir",
        final_pkl_override=final_pkl,
    )
    detector.name = model_name
    stage_detect(seq, detector, out_root, score_thr=score_thr, max_frames=n)
    stage_render(seq, model_name, out_root, score_thr=score_thr, max_frames=n)
    stage_video(out_root, model_name)
    print(f"[{name}] rendered {n} frames -> {out_root / model_name}")


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["build", "fuse", "render", "all"], default="all")
    p.add_argument("--name", default=None, help="run a single experiment by name")
    p.add_argument("--seq", default="/raid/exi/boreas-2024-12-04-11-45")
    p.add_argument("--score-thr", type=float, default=0.5)
    args = p.parse_args()

    experiments = {
        "expA": dict(include_pp=True, weighted=True),
        "expB": dict(include_pp=True, weighted=False),
        "expC": dict(include_pp=False, weighted=False),
        # expD: drop Waymo VoxelRCNN entirely; PP=3, Lyft=2, nuScenes=1
        "expD": dict(include_pp=True, weighted=True,
                     exclude_sources=("waymo_pretrained",)),
    }
    if args.name:
        experiments = {args.name: experiments[args.name]}

    for name, kw in experiments.items():
        if args.stage in ("build", "fuse", "all"):
            ps_cfg = build_experiment(name, **kw)
        if args.stage in ("fuse", "all"):
            fuse(name, ps_cfg)
        if args.stage in ("render", "all"):
            render(name, args.seq, args.score_thr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
