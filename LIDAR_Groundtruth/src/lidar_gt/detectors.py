"""Load detector outputs into per-frame `Boxes`.

Two formats appear in this pipeline:

  ``ms3d_pkl``      MS3D ``final_ps_dict.pkl`` — the fused FT MS3D Ensemble labels:
                    {fid: {gt_boxes (N,9 [x,y,z,l,w,h,yaw,cls,score]), track_ids}}.
                    This is the output we render, evaluate, and build tracks from.
  ``openpcdet_pkl`` one detection head's ``result.pkl`` — a list of
                    {frame_id, boxes_lidar (N,7+), score, name}. Useful for
                    inspecting an individual view; not needed for the fused run.

Boxes are stored in the SHIFT_COOR-shifted frame; ``shift_z`` undoes it (2.05
since 2026-06-10).
"""
from __future__ import annotations
import pickle
from typing import Dict
import numpy as np

from .boxes import Boxes

CLS_ID_TO_NAME = {1: "Vehicle", 2: "Pedestrian", 3: "Cyclist"}


def load_ms3d_labels(path: str, shift_z: float = 2.05) -> Dict[str, Boxes]:
    """Load an MS3D final_ps_dict.pkl into {frame_id: Boxes}."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    out = {}
    for fid, e in data.items():
        gb = np.asarray(e["gt_boxes"], dtype=np.float64)
        if gb.shape[0] == 0:
            out[str(fid)] = Boxes.empty()
            continue
        b = gb[:, :7].copy()
        b[:, 2] -= shift_z
        names = [CLS_ID_TO_NAME.get(int(abs(c)), "Vehicle") for c in gb[:, 7]]
        out[str(fid)] = Boxes(b, scores=gb[:, 8], labels=names, track_ids=e.get("track_ids"),
                              velocities=e.get("global_velocity"))
    return out


def load_openpcdet_result(path: str, shift_z: float = 0.0) -> Dict[str, Boxes]:
    """Load one head's OpenPCDet/MS3D result.pkl into {frame_id: Boxes}."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    out = {}
    for fr in data:
        b = np.asarray(fr["boxes_lidar"], dtype=np.float64)[:, :7].copy()
        if shift_z:
            b[:, 2] -= shift_z
        out[str(fr["frame_id"])] = Boxes(b, scores=fr.get("score"), labels=fr.get("name"))
    return out
