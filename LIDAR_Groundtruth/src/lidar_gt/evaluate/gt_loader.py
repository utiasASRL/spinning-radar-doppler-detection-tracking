"""Load boreas-objects-v1 ground-truth labels into the common eval schema.

Per the dataset readme, each label file is whitespace-separated, one box per line:
    uuid type h w l x y z yaw numPoints

- (x, y, z) is the box centre in **lidar frame** (x-fwd, y-left, z-up).
- (h, w, l) is height/width/length (note the order — we reorder to our convention).
- yaw is rotation around Z in [-pi, pi].
- uuid is stable across frames for the same physical object (= track id).

We expose two entry points:
    load_gt(root, split, label_kind)  -> dict[frame_id_str -> per-frame dict]
    load_split_frame_ids(root, split) -> list[str] of frame ids in the split

label_kind:
    'detection' — only observable boxes (use for detection metrics)
    'tracking'  — full track presence inc. occluded (use for tracking metrics)

split:
    'labelled' — all 4951 publicly-labelled frames (this is the only set we can score)
    'test_times_no_gt' — the 2160 frames in test_times.txt (NO labels available; for
                        prediction generation on the withheld official benchmark set)

Note: Boreas's `test_times.txt` lists the timestamps of the official withheld test
benchmark — the dataset authors do NOT release GT for those frames. The set is
strictly disjoint from the labelled frames. To do in-house evaluation we use the
4951 labelled frames (pyboreas's obj_train) as the GT pool.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List

import numpy as np


# Box layout in our common schema: [x, y, z, dx, dy, dz, yaw]
# Mapping from Boreas (h, w, l) -> our (dx=l, dy=w, dz=h).
_DX_IS = 4  # length
_DY_IS = 3  # width
_DZ_IS = 2  # height

_CANONICAL_CLASSES = ("Car", "Pedestrian", "Cyclist", "Misc")


def _uuid_to_int(uuid_str: str) -> int:
    """Stable 63-bit int per uuid so we can use np.int64 track IDs."""
    h = hashlib.blake2b(uuid_str.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "big", signed=False) >> 1  # keep positive int64


def _read_one_label_file(path: Path) -> dict:
    """Parse a single Boreas labels_*/<frame_id>.txt file."""
    if not path.is_file():
        return _empty_entry()
    rows = []
    with open(path) as f:
        for ln in f:
            parts = ln.strip().split()
            if len(parts) < 10:
                continue
            rows.append(parts)
    if not rows:
        return _empty_entry()

    n = len(rows)
    boxes = np.zeros((n, 7), dtype=np.float32)
    scores = np.ones(n, dtype=np.float32)
    classes = np.empty(n, dtype=object)
    track_ids = np.zeros(n, dtype=np.int64)
    num_pts = np.zeros(n, dtype=np.int64)

    for i, parts in enumerate(rows):
        uuid_s, type_s = parts[0], parts[1]
        # Boreas .txt format: the readme says "height, width, length" for
        # parts[2..4], but the actual file order is LENGTH, WIDTH, HEIGHT
        # (verified empirically — the first column is ~4.7m for cars, which
        # is length). The pyboreas tutorial confirms this too via the
        # truck.extent[0] reference (length along the forward axis).
        l, w, h = float(parts[2]), float(parts[3]), float(parts[4])
        x, y, z = float(parts[5]), float(parts[6]), float(parts[7])
        yaw = float(parts[8])
        npts = int(parts[9])

        # Yaw is stored as-is from the txt (rotation around z, CCW from world+x,
        # length axis along world+x at yaw=0). Same convention as mmdet3d LIDAR
        # mode and our bev_iou.
        # NOTE: an earlier +π/2 shift was applied here based on a single test
        # pair against pp-waymo predictions; visual inspection on multiple
        # frames showed it rotated cars perpendicular to their actual motion.
        # Reverted 2026-05-18. If a specific predictor emits yaws shifted from
        # this convention, fix it in that predictor's adapter, NOT here.
        boxes[i] = (x, y, z, l, w, h, yaw)
        classes[i] = type_s if type_s in _CANONICAL_CLASSES else "Misc"
        track_ids[i] = _uuid_to_int(uuid_s)
        num_pts[i] = npts

    return {
        "boxes": boxes,
        "scores": scores,
        "classes": classes,
        "track_ids": track_ids,
        "num_pts": num_pts,
    }


def _empty_entry() -> dict:
    return {
        "boxes": np.zeros((0, 7), dtype=np.float32),
        "scores": np.zeros((0,), dtype=np.float32),
        "classes": np.empty((0,), dtype=object),
        "track_ids": np.zeros((0,), dtype=np.int64),
        "num_pts": np.zeros((0,), dtype=np.int64),
    }


def load_split_frame_ids(root: str | Path, split: str = "labelled") -> List[str]:
    """Return the list of frame-id strings for a split.

    'labelled'         -> every frame that has a label file (4951 frames; the
                          ONLY split we have GT for; this is the default).
    'test_times_no_gt' -> contents of test_times.txt (2160 frames in the official
                          withheld benchmark; no labels exist on disk).
    """
    root = Path(root)
    if split == "labelled":
        return sorted(p.stem for p in (root / "labels_detection").glob("*.txt"))
    if split == "test_times_no_gt":
        return [
            ln.strip() for ln in (root / "test_times.txt").read_text().splitlines()
            if ln.strip()
        ]
    raise ValueError(f"unknown split {split!r}; expected 'labelled' or 'test_times_no_gt'")


def load_gt(
    root: str | Path,
    split: str = "labelled",
    label_kind: str = "detection",
) -> Dict[str, dict]:
    """Load boreas-objects-v1 GT into the common per-frame schema.

    Returns: dict {frame_id_str: per-frame dict}
    """
    root = Path(root)
    if label_kind == "detection":
        sub = "labels_detection"
    elif label_kind == "tracking":
        sub = "labels_tracking"
    else:
        raise ValueError(f"unknown label_kind {label_kind!r}")
    label_dir = root / sub

    frame_ids = load_split_frame_ids(root, split)
    out: Dict[str, dict] = {}
    for fid in frame_ids:
        out[fid] = _read_one_label_file(label_dir / f"{fid}.txt")
    return out


def summarise(gt: Dict[str, dict]) -> dict:
    """Quick stats over a loaded GT dict — for sanity-checking parsers."""
    n_frames = len(gt)
    n_boxes = sum(int(v["boxes"].shape[0]) for v in gt.values())
    per_class: dict = {c: 0 for c in _CANONICAL_CLASSES}
    unique_tids = set()
    for v in gt.values():
        for c in v["classes"]:
            per_class[c] = per_class.get(c, 0) + 1
        unique_tids.update(int(t) for t in v["track_ids"])
    return {
        "n_frames": n_frames,
        "n_boxes": n_boxes,
        "per_class": per_class,
        "n_unique_tracks": len(unique_tids),
    }


# CLI for quick sanity checks.
if __name__ == "__main__":
    import argparse
    import json

    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/raid/exi/boreas-objects-v1")
    p.add_argument("--split", choices=("labelled", "test_times_no_gt"), default="labelled")
    p.add_argument("--label-kind", choices=("detection", "tracking"), default="detection")
    p.add_argument("--frame", default=None,
                   help="if set, print the rows for that frame_id and exit")
    args = p.parse_args()

    if args.frame:
        entry = _read_one_label_file(
            Path(args.root) / (
                "labels_detection" if args.label_kind == "detection" else "labels_tracking"
            ) / f"{args.frame}.txt")
        print(f"frame {args.frame}: {entry['boxes'].shape[0]} boxes")
        for i in range(entry["boxes"].shape[0]):
            print(f"  {entry['classes'][i]:11s}  box={entry['boxes'][i].tolist()}  "
                  f"tid={int(entry['track_ids'][i])}  npts={int(entry['num_pts'][i])}")
    else:
        gt = load_gt(args.root, args.split, args.label_kind)
        print(json.dumps(summarise(gt), indent=2))
