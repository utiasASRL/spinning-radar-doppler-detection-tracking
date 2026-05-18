"""Adapter for an OpenPCDet-style `result.pkl` produced by MS3D's source
detectors (`test.py` output).

Schema (per frame entry in the list):
  {
    'frame_id':     str | int,                 # lidar timestamp (microseconds)
    'name':         np.ndarray[N] dtype=object # 'Vehicle' | 'Pedestrian' | 'Cyclist'
    'score':        np.ndarray[N] dtype=float32
    'boxes_lidar':  np.ndarray[N, 7] [x,y,z,dx,dy,dz,yaw] in LIDAR + SHIFT_COOR z=+2
    'pred_labels':  np.ndarray[N] dtype=int64 (1=Veh, 2=Ped, 3=Cyc)
  }

MS3D adds SHIFT_COOR=[0,0,2] to lidar points during inference, so the box
centers come out with z' = z_lidar + 2. We undo that here so the boxes
arrive in the same lidar frame our GT uses.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np

from . import normalize_class


def load(
    path: str,
    *,
    frame_id_whitelist: Optional[Iterable[str]] = None,
    shift_z: float = 2.0,
) -> Dict[str, dict]:
    """Load a single OpenPCDet `result.pkl` into the common eval schema.

    Args:
        path: absolute path to the .pkl file.
        frame_id_whitelist: if given, only frames whose stringified frame_id
            is in the set are loaded.
        shift_z: subtract this from box z to undo MS3D's SHIFT_COOR.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"openpcdet_pkl: not a file: {p}")
    with open(p, "rb") as f:
        data = pickle.load(f)
    if not isinstance(data, list):
        raise ValueError(f"openpcdet_pkl: expected list of per-frame dicts, got {type(data)}")

    whitelist = set(map(str, frame_id_whitelist)) if frame_id_whitelist is not None else None
    out: Dict[str, dict] = {}
    for entry in data:
        fid = str(entry["frame_id"])
        if whitelist is not None and fid not in whitelist:
            continue
        boxes = np.asarray(entry.get("boxes_lidar", []), dtype=np.float32).reshape(-1, 7)
        if shift_z != 0 and boxes.shape[0] > 0:
            boxes[:, 2] -= shift_z
        scores = np.asarray(entry.get("score", []), dtype=np.float32)
        names_raw = np.asarray(entry.get("name", []), dtype=object)
        classes = np.array([normalize_class(str(n)) for n in names_raw], dtype=object)
        # Source detectors don't carry track IDs.
        track_ids = np.full(boxes.shape[0], -1, dtype=np.int64)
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
    p.add_argument("--pkl", required=True)
    args = p.parse_args()
    preds = load(args.pkl)
    per_class: dict = {}
    for v in preds.values():
        for c in v["classes"]:
            per_class[c] = per_class.get(c, 0) + 1
    print(_j.dumps({
        "n_frames": len(preds),
        "n_boxes": sum(int(v["boxes"].shape[0]) for v in preds.values()),
        "per_class": per_class,
    }, indent=2))
