"""Run all MS3D detector variants (6 per detector x N detectors) against the
Boreas frames-200-400 dataset (boreas_f200).

Mirrors the launch pattern that was used for the 0-200 runs, but:
  - target_dataset is still 'custom' (the only enum the vendored
    compatibility_utils.py knows), but we override DATA_CONFIG_TAR.DATA_PATH
    via `--set` to point at `../data/boreas_f200`.
  - eval_tag gets a `_f200` suffix so result.pkls land in fresh dirs and don't
    clobber the 0-200 runs.

Each variant = (sweeps in {1,2,4}) x (tta in {0,3}) = 6 per detector.

Usage:
    conda run -n ms3d python -m scripts.run_ms3d_variants_f200 \\
        --detectors lyft nuscenes waymo waymo_pvrcnn
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

MS3D_TOOLS = Path("/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/tools")

# (source_tag, src_sweeps_token, cfg_stem, ckpt_stem)
# src_sweeps_token is the leading part of eval_tag — matches the 0-200 convention
DETECTORS = {
    "lyft_anchor": ("lyft3xyzt", "lyft_pretrained",
                    "lyft_voxel_rcnn_anchorhead_3f_xyzt_allcls"),
    "lyft_center": ("lyft3xyzt", "lyft_pretrained",
                    "lyft_voxel_rcnn_centerhead_3f_xyzt_allcls"),
    "nuscenes_anchor": ("nusc10xyzt", "nuscenes_pretrained",
                        "nuscenes_voxel_rcnn_anchorhead_10f_xyzt_allcls"),
    "nuscenes_center": ("nusc10xyzt", "nuscenes_pretrained",
                        "nuscenes_voxel_rcnn_centerhead_10f_xyzt_allcls"),
    "waymo_anchor": ("waymo4xyzt", "waymo_pretrained",
                     "waymo_voxel_rcnn_anchorhead_4f_xyzt_allcls"),
    "waymo_center": ("waymo4xyzt", "waymo_pretrained",
                     "waymo_voxel_rcnn_centerhead_4f_xyzt_allcls"),
    "waymo_pvrcnn_anchor": ("waymopv4xyzt", "waymo_pretrained",
                            "waymo_pv_rcnn_plusplus_resnet_anchorhead_4f_xyzt_allcls"),
    "waymo_pvrcnn_center": ("waymopv4xyzt", "waymo_pretrained",
                            "waymo_pv_rcnn_plusplus_resnet_centerhead_4f_xyzt_allcls"),
}

GROUPS = {
    "lyft": ["lyft_anchor", "lyft_center"],
    "nuscenes": ["nuscenes_anchor", "nuscenes_center"],
    "waymo": ["waymo_anchor", "waymo_center"],
    "waymo_pvrcnn": ["waymo_pvrcnn_anchor", "waymo_pvrcnn_center"],
}

SWEEPS = [1, 2, 4]
TTA_VARIANTS = [(0, "notta"), (3, "rwf_rwr")]


def run_variant(src_tag: str, src_dir: str, model: str, sweeps: int, tta: int,
                tta_tag: str, batch_size: int = 8) -> int:
    eval_tag = f"{src_tag}_custom{sweeps}xyzt_{tta_tag}_f200"
    cfg = f"../model_zoo/{src_dir}/cfgs/{model}.yaml"
    ckpt = f"../model_zoo/{src_dir}/{model}.pth"
    cmd = [
        sys.executable, "test.py",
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
        "DATA_CONFIG_TAR.DATA_PATH", "../data/boreas_f200",
    ]
    print(f"=== {model} sweeps={sweeps} tta={tta} ===", flush=True)
    return subprocess.run(cmd, cwd=str(MS3D_TOOLS)).returncode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--groups", nargs="+", default=list(GROUPS.keys()),
                   choices=list(GROUPS.keys()))
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()

    failures = []
    for group in args.groups:
        for det in GROUPS[group]:
            src_tag, src_dir, model = DETECTORS[det]
            for sweeps in SWEEPS:
                for tta, tta_tag in TTA_VARIANTS:
                    rc = run_variant(src_tag, src_dir, model, sweeps, tta, tta_tag,
                                     batch_size=args.batch_size)
                    if rc != 0:
                        failures.append((det, sweeps, tta, rc))
                        print(f"  -> FAIL rc={rc}", flush=True)
    if failures:
        print(f"\n[run_ms3d_variants_f200] {len(failures)} failures:")
        for f in failures:
            print(f"  {f}")
        return 1
    print("ALL_F200_VARIANTS_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
