"""Load per-frame JSON predictions written by `lidar_gt/io/preds.py`.

This is the format used by the existing mmdet3d-backed pipeline
(`boreas_run.py`) for individual models: centerpoint_nus, pointpillars_*,
pv_rcnn_kitti, bevfusion_lidar_nus, and the rest of the registry.

Layout on disk:
    <preds_dir>/<frame_id>.json

The JSON schema (per io/preds.py): saved by save_predictions() which writes
    {
      'frame_id': str,
      'model': str,
      'bboxes_3d':  list  (N, 7) [x,y,z,dx,dy,dz,yaw]   lidar frame, already lidar-frame
      'scores_3d':  list  (N,)
      'labels_3d':  list  (N,) int
      'label_names': list (N,) str
      'track_ids':  list  (N,) int     (optional)
    }
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np

from . import normalize_class


def load(
    path: str,
    *,
    frame_id_whitelist: Optional[Iterable[str]] = None,
    yaw_offset_rad: float = 0.0,
) -> Dict[str, dict]:
    """`path` should be the directory containing the <frame_id>.json files.

    `frame_id_whitelist` lets the runner restrict to a subset (e.g. only
    frames present in GT).

    yaw_offset_rad: optional model-specific yaw correction added at load
        time. Default 0 (no shift). Only configure this when a specific
        model is known to emit yaws in a different convention from Boreas
        GT (e.g. pp-waymo on Boreas has a known +π/2 yaw quirk; its
        registry entry sets yaw_offset_rad=-π/2 to compensate). Do NOT
        use this as a generic fixup — most mmdet3d models emit yaws in
        the same convention as Boreas GT.
    """
    p = Path(path)
    if not p.is_dir():
        raise FileNotFoundError(f"per_frame_json: not a directory: {p}")

    whitelist = set(frame_id_whitelist) if frame_id_whitelist is not None else None
    out: Dict[str, dict] = {}
    for jp in p.glob("*.json"):
        fid = jp.stem
        if whitelist is not None and fid not in whitelist:
            continue
        with open(jp) as f:
            d = json.load(f)
        boxes = np.asarray(d.get("bboxes_3d", []), dtype=np.float32).reshape(-1, 7)
        if yaw_offset_rad != 0 and boxes.shape[0] > 0:
            boxes[:, 6] += yaw_offset_rad
        scores = np.asarray(d.get("scores_3d", []), dtype=np.float32)
        names_raw = d.get("label_names") or d.get("labels_3d") or []
        classes = np.array([normalize_class(n) for n in names_raw], dtype=object)
        tids_raw = d.get("track_ids")
        if tids_raw is not None and len(tids_raw) == boxes.shape[0]:
            track_ids = np.asarray(tids_raw, dtype=np.int64)
        else:
            track_ids = np.full(boxes.shape[0], -1, dtype=np.int64)
        if classes.shape[0] != boxes.shape[0]:
            # length mismatch: pad classes with 'Misc' so eval doesn't crash.
            classes = np.array(
                [classes[i] if i < classes.shape[0] else "Misc"
                 for i in range(boxes.shape[0])], dtype=object)
        out[fid] = {
            "boxes": boxes,
            "scores": scores,
            "classes": classes,
            "track_ids": track_ids,
        }
    return out


if __name__ == "__main__":
    import argparse, json as _j
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    args = p.parse_args()
    preds = load(args.dir)
    per_class: dict = {}
    for v in preds.values():
        for c in v["classes"]:
            per_class[c] = per_class.get(c, 0) + 1
    print(_j.dumps({
        "n_frames": len(preds),
        "n_boxes": sum(int(v["boxes"].shape[0]) for v in preds.values()),
        "per_class": per_class,
    }, indent=2))
