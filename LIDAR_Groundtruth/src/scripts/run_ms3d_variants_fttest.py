"""Run all MS3D source-detector variants against boreas-objects-phase1.

This is the run_ms3d_variants_f200.py recipe pointed at the boreas-objects-v1
phase-1 subset (952 lidar frames across 4 clips). Each variant writes its own
result.pkl under output/model_zoo/<src_dir>/cfgs/<model>/default/eval/<...>/.

48 paths total (8 detectors × 3 sweeps × 2 TTA). Run on 2 GPUs in parallel
(default GPUs 2 and 3 — Phase 1 singles are using GPUs 0/1).

Usage:
    conda run -n ms3d python -m scripts.run_ms3d_variants_objects --gpus 2 3
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

MS3D_TOOLS = Path("/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/tools")
MS3D_PY = "/home/exi/miniconda3/envs/ms3d/bin/python"

# Mirrors the recipe from run_ms3d_variants_f200.py but with an _objects eval_tag.
DETECTORS = {
    "lyft_anchor":          ("lyft3xyzt", "lyft_pretrained",
                             "lyft_voxel_rcnn_anchorhead_3f_xyzt_allcls"),
    "lyft_center":          ("lyft3xyzt", "lyft_pretrained",
                             "lyft_voxel_rcnn_centerhead_3f_xyzt_allcls"),
    "nuscenes_anchor":      ("nusc10xyzt", "nuscenes_pretrained",
                             "nuscenes_voxel_rcnn_anchorhead_10f_xyzt_allcls"),
    "nuscenes_center":      ("nusc10xyzt", "nuscenes_pretrained",
                             "nuscenes_voxel_rcnn_centerhead_10f_xyzt_allcls"),
    "waymo_anchor":         ("waymo4xyzt", "waymo_pretrained",
                             "waymo_voxel_rcnn_anchorhead_4f_xyzt_allcls"),
    "waymo_center":         ("waymo4xyzt", "waymo_pretrained",
                             "waymo_voxel_rcnn_centerhead_4f_xyzt_allcls"),
    "waymo_pvrcnn_anchor":  ("waymopv4xyzt", "waymo_pretrained",
                             "waymo_pv_rcnn_plusplus_resnet_anchorhead_4f_xyzt_allcls"),
    "waymo_pvrcnn_center":  ("waymopv4xyzt", "waymo_pretrained",
                             "waymo_pv_rcnn_plusplus_resnet_centerhead_4f_xyzt_allcls"),
}
SWEEPS = [1, 2, 4]
TTA_VARIANTS = [(0, "notta"), (3, "rwf_rwr")]
DATA_PATH = "../data/boreas_objects_ft_testonly"
EVAL_TAG_SUFFIX = "_fttest"   # held-out test-clip source detections for FT ensemble


def variants() -> list:
    """Cartesian product of (detector, sweep, tta) tuples."""
    out = []
    for det_name, (src_tag, src_dir, model) in DETECTORS.items():
        for sweeps in SWEEPS:
            for tta, tta_tag in TTA_VARIANTS:
                out.append((det_name, src_tag, src_dir, model, sweeps, tta, tta_tag))
    return out


def cmd_for(src_tag, src_dir, model, sweeps, tta, tta_tag, batch_size):
    eval_tag = f"{src_tag}_custom{sweeps}xyzt_{tta_tag}{EVAL_TAG_SUFFIX}"
    cfg = f"../model_zoo/{src_dir}/cfgs/{model}.yaml"
    ckpt = f"../model_zoo/{src_dir}/{model}.pth"
    return [
        MS3D_PY, "test.py",
        "--cfg_file", cfg,
        "--ckpt", ckpt,
        "--eval_tag", eval_tag,
        "--target_dataset", "custom",
        "--sweeps", str(sweeps),
        "--batch_size", str(batch_size),
        "--use_tta", str(tta),
        "--set",
        "DATA_CONFIG_TAR.DATA_SPLIT.test", "train",
        "MODEL.POST_PROCESSING.EVAL_METRIC", "none",
        "DATA_CONFIG_TAR.DATA_PATH", DATA_PATH,
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", type=int, nargs="+", default=[2, 3],
                   help="GPU indices to fan jobs across (one variant per GPU at a time).")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--log-dir", default="/raid/exi/eval/boreas_objects_v1/phase2_logs")
    p.add_argument("--detectors", nargs="+", default=None,
                   help="Optional subset of detector keys to run (defaults to all 8).")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    log_dir = Path(args.log_dir); log_dir.mkdir(parents=True, exist_ok=True)

    all_v = variants()
    if args.detectors:
        keep = set(args.detectors)
        all_v = [v for v in all_v if v[0] in keep]
    print(f"[run_ms3d_objects] {len(all_v)} variants, fanout across GPUs {args.gpus}",
          file=sys.stderr)

    # Simple per-GPU queue: assign variants to GPU slots, run sequentially per GPU,
    # GPUs run in parallel. Each GPU keeps one Python process alive at a time.
    per_gpu = {g: [] for g in args.gpus}
    for i, v in enumerate(all_v):
        per_gpu[args.gpus[i % len(args.gpus)]].append(v)

    procs = {}
    for g in args.gpus:
        # Build a single bash that runs each variant on this GPU sequentially
        lines = ["set -e"]
        for det_name, src_tag, src_dir, model, sweeps, tta, tta_tag in per_gpu[g]:
            cmd = cmd_for(src_tag, src_dir, model, sweeps, tta, tta_tag, args.batch_size)
            lines.append(f"echo '=== GPU{g}: {det_name} sweeps={sweeps} tta={tta_tag} ==='")
            lines.append(" ".join(f'"{c}"' if " " in c else c for c in cmd))
        script = "\n".join(lines)
        log = log_dir / f"gpu{g}.log"
        if args.dry_run:
            print(f"\n--- GPU {g} would run ({len(per_gpu[g])} variants) ---")
            print(script[:500] + "..." if len(script) > 500 else script)
            continue
        print(f"[run_ms3d_objects] GPU {g}: {len(per_gpu[g])} variants -> {log}",
              file=sys.stderr)
        env_str = f"CUDA_VISIBLE_DEVICES={g}"
        procs[g] = subprocess.Popen(
            ["bash", "-c", script],
            cwd=str(MS3D_TOOLS),
            env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": str(g)},
            stdout=open(log, "w"),
            stderr=subprocess.STDOUT,
        )

    if args.dry_run:
        return 0

    print(f"[run_ms3d_objects] watching {len(procs)} GPU workers (pids: "
          f"{ {g: p.pid for g, p in procs.items()} })", file=sys.stderr)
    t0 = time.time()
    failed = []
    for g, p in procs.items():
        rc = p.wait()
        elapsed = time.time() - t0
        if rc != 0:
            print(f"[run_ms3d_objects] GPU {g} FAILED rc={rc} after {elapsed/60:.1f}min",
                  file=sys.stderr)
            failed.append(g)
        else:
            print(f"[run_ms3d_objects] GPU {g} done in {elapsed/60:.1f}min",
                  file=sys.stderr)
    print(f"[run_ms3d_objects] all GPUs finished. Failures: {failed}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
