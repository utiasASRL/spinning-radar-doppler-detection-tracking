"""JSON schema for per-frame predictions. Single source of truth.

{
  "frame": "1733330730809936",
  "model": "centerpoint_nus",
  "bboxes_3d": [[x,y,z,dx,dy,dz,yaw], ...],
  "scores_3d": [...],
  "labels_3d": [int, ...],
  "label_names": ["car", ...] | null,
  "track_ids":   [int, ...] | null   # filled in by tracker stage
}
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import numpy as np

from lidar_gt.detectors.base import Detections


def save_predictions(
    out_path: str | Path,
    frame: str,
    model: str,
    detections: Detections,
    track_ids: Optional[List[int]] = None,
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "frame": frame,
        "model": model,
        "bboxes_3d": detections.bboxes_3d.tolist(),
        "scores_3d": detections.scores.tolist(),
        "labels_3d": detections.labels.tolist(),
        "label_names": detections.label_names,
        "track_ids": list(track_ids) if track_ids is not None else None,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f)


def load_predictions(path: str | Path):
    """Returns (Detections, frame, model, track_ids)."""
    with open(path) as f:
        d = json.load(f)
    det = Detections(
        bboxes_3d=np.asarray(d["bboxes_3d"], dtype=np.float32).reshape(-1, 7),
        scores=np.asarray(d["scores_3d"], dtype=np.float32),
        labels=np.asarray(d["labels_3d"], dtype=np.int64),
        label_names=d.get("label_names"),
    )
    return det, d["frame"], d["model"], d.get("track_ids")
