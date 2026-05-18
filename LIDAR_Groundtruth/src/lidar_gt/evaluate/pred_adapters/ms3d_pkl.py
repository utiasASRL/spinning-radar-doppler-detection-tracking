"""Load MS3D++'s final_ps_dict.pkl into the common eval schema.

MS3D format (per task.md):
    {frame_id_str: {
        gt_boxes:        (N, 9) [x, y, z, dx, dy, dz, yaw, class_id, score]
                         class_id ∈ {-3,-2,-1,1,2,3}, sign marks training mask
        num_pts:         (N,)
        memory_counter:  (N,)
        track_ids:       (N,)   int  — optional, present when DetZero converter wrote them
    }}

Coordinate frame: MS3D applies SHIFT_COOR z=+2.0 during inference. Boxes in
final_ps_dict.pkl are in the SHIFTED frame; we subtract z=2.0 here so the
boxes line up with the boreas-objects-v1 GT (which is in unshifted lidar frame).

This adapter covers BOTH:
  - raw MS3D + SimpleTrack outputs (final_ps_dict.pkl)
  - MS3D + DetZero refined outputs (final_ps_dict.pkl or final_ps_dict_refined.pkl,
    same schema — the DetZero converter writes track_ids into the same key)
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict

import numpy as np

from . import normalize_class


SHIFT_Z_DEFAULT = 2.0


def load(path: str, *, shift_z: float = SHIFT_Z_DEFAULT) -> Dict[str, dict]:
    path = Path(path)
    with open(path, "rb") as f:
        ps = pickle.load(f)

    out: Dict[str, dict] = {}
    has_tid_warned = False
    for fid, entry in ps.items():
        if not isinstance(entry, dict):
            continue
        arr = np.asarray(entry.get("gt_boxes", np.zeros((0, 9))), dtype=np.float32)
        if arr.size == 0 or arr.shape[0] == 0:
            out[str(fid)] = _empty()
            continue
        n = arr.shape[0]
        boxes = arr[:, :7].copy()
        boxes[:, 2] -= shift_z  # un-shift z so we land in lidar frame
        cls_raw = arr[:, 7] if arr.shape[1] > 7 else np.zeros(n)
        scores = (arr[:, 8] if arr.shape[1] > 8 else np.ones(n)).astype(np.float32)
        classes = np.array([normalize_class(c) for c in cls_raw], dtype=object)

        tids_raw = entry.get("track_ids", None)
        if tids_raw is not None and len(tids_raw) == n:
            track_ids = np.asarray(tids_raw, dtype=np.int64)
        else:
            track_ids = np.full(n, -1, dtype=np.int64)
            if not has_tid_warned and tids_raw is not None and len(tids_raw) != n:
                print(f"[ms3d_pkl] warning: track_ids length mismatch on {fid}; "
                      f"emitting -1 (no tracker) for affected frames")
                has_tid_warned = True

        out[str(fid)] = {
            "boxes": boxes,
            "scores": scores,
            "classes": classes,
            "track_ids": track_ids,
        }
    return out


def _empty() -> dict:
    return {
        "boxes": np.zeros((0, 7), dtype=np.float32),
        "scores": np.zeros((0,), dtype=np.float32),
        "classes": np.empty((0,), dtype=object),
        "track_ids": np.zeros((0,), dtype=np.int64),
    }


if __name__ == "__main__":
    import argparse, json
    p = argparse.ArgumentParser()
    p.add_argument("--pkl", required=True)
    p.add_argument("--shift-z", type=float, default=SHIFT_Z_DEFAULT)
    args = p.parse_args()
    preds = load(args.pkl, shift_z=args.shift_z)
    n_total = sum(int(v["boxes"].shape[0]) for v in preds.values())
    per_class: dict = {}
    for v in preds.values():
        for c in v["classes"]:
            per_class[c] = per_class.get(c, 0) + 1
    has_tids = sum(1 for v in preds.values() if (v["track_ids"] >= 0).any())
    print(json.dumps({
        "n_frames": len(preds),
        "n_boxes": n_total,
        "per_class": per_class,
        "frames_with_track_ids": has_tids,
    }, indent=2))
