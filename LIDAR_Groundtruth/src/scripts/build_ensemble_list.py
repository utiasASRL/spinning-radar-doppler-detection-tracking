"""Build ensemble_detections.txt for MS3D++ from VoxelRCNN detector outputs.

Lineup (36 voting paths = 6 detectors x 6 sweep/TTA variants):
  - Waymo   VoxelRCNN Anchor + Center  (closest sensor domain to Boreas 128-beam)
  - Lyft    VoxelRCNN Anchor + Center  (40+64-beam, mid density)
  - nuScenes VoxelRCNN Anchor + Center (32-beam, sparsest)

Per-source weighting (the int multipliers in the KBF kernel-density fusion):
  Waymo=3, Lyft=2, nuScenes=1 — weight by beam count / vertical resolution
  proximity to Boreas. Higher weight = that source pulls the fused box harder.

PointPillars-Waymo is intentionally excluded now that we have real Waymo
VoxelRCNN detectors.

Each line: <abs_pkl_path>,<vehicle_weight>,<ped_weight>,<cyclist_weight>
"""
from __future__ import annotations

import sys
from pathlib import Path

MS3D_ROOT = Path("/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D")
OUTPUT_ROOT = MS3D_ROOT / "output" / "model_zoo"
ENS_TXT = MS3D_ROOT / "tools" / "cfgs" / "target_custom" / "label_generation" / "round1" / "cfgs" / "ensemble_detections.txt"

# Per-source weight: weigh by sensor-density proximity to Boreas (128-beam).
SOURCE_WEIGHTS = {
    "waymo_pretrained": 3,     # 64-beam, closest
    "lyft_pretrained": 2,      # 40+64-beam, mid
    "nuscenes_pretrained": 1,  # 32-beam, sparsest
}


def main():
    pkls = sorted(OUTPUT_ROOT.glob("*/cfgs/*/default/eval/*/val/*/result.pkl"))
    # Drop any smoke-test artifacts
    pkls = [p for p in pkls if "smoketest" not in str(p)]

    lines = []
    counts = {}
    for p in pkls:
        # path: .../model_zoo/<source>_pretrained/cfgs/...
        parts = p.parts
        try:
            source = parts[parts.index("model_zoo") + 1]
        except (ValueError, IndexError):
            print(f"  skip (cannot parse source): {p}", file=sys.stderr)
            continue
        w = SOURCE_WEIGHTS.get(source)
        if w is None:
            print(f"  skip (unknown source '{source}'): {p}", file=sys.stderr)
            continue
        lines.append(f"{p},{w},{w},{w}")
        counts[source] = counts.get(source, 0) + 1

    if not lines:
        print("ERROR: no result.pkls found", file=sys.stderr)
        return 1

    ENS_TXT.write_text("\n".join(lines) + "\n")
    print(f"[build_ensemble_list] wrote {ENS_TXT}")
    for src, n in sorted(counts.items()):
        print(f"  {src:24s}  {n:2d} paths  weight {SOURCE_WEIGHTS[src]}")
    print(f"  TOTAL: {len(lines)} voting paths")
    return 0


if __name__ == "__main__":
    sys.exit(main())
