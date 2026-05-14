"""Build ensemble_detections.txt for MS3D++ from all detector outputs.

Includes:
  - 24 OpenPCDet result.pkls (4 VoxelRCNN detectors x 6 TTA variants)
  - 6 PP-Waymo result.pkls (from tta_variants.py)
  - Optionally the single PP-Waymo (no TTA, sweeps=1) we wrote earlier

Each line: <abs_pkl_path>,<vehicle_weight>,<ped_weight>,<cyclist_weight>
"""
from __future__ import annotations

import sys
from pathlib import Path


MS3D_ROOT = Path("/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D")
OUTPUT_ROOT = MS3D_ROOT / "output" / "model_zoo"
PP_WAYMO_TTA_DIR = Path("/raid/exi/ms3d_workdir/external_dets/pp_waymo_tta")
ENS_TXT = MS3D_ROOT / "tools" / "cfgs" / "target_custom" / "label_generation" / "round1" / "cfgs" / "ensemble_detections.txt"


def find_voxel_rcnn_pkls():
    """All 24 result.pkls from the test.py runs (4 cfgs x 6 TTA variants)."""
    pkls = sorted(OUTPUT_ROOT.glob("*/cfgs/*/default/eval/*/val/*/result.pkl"))
    return pkls


def find_pp_waymo_tta_pkls():
    return sorted(PP_WAYMO_TTA_DIR.glob("*.pkl"))


def main():
    voxel = find_voxel_rcnn_pkls()
    pp = find_pp_waymo_tta_pkls()
    print(f"[build_ensemble_list] voxel_rcnn pkls: {len(voxel)}")
    print(f"[build_ensemble_list] pp_waymo tta pkls: {len(pp)}")
    if len(voxel) == 0:
        print("ERROR: no voxel_rcnn results found", file=sys.stderr)
        return 1
    lines = []
    for p in voxel:
        lines.append(f"{p},1,1,1")
    for p in pp:
        lines.append(f"{p},1,1,1")
    ENS_TXT.write_text("\n".join(lines) + "\n")
    print(f"[build_ensemble_list] wrote {ENS_TXT} ({len(lines)} sources)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
