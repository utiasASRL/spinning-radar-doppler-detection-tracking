"""Geometry helpers — oriented BEV IoU (shapely), used by tracking eval/association.

3D detection IoU/mAP is delegated to pyboreas (eval.py); this is the lightweight
BEV IoU we need for tracking-metric matching.
"""
from __future__ import annotations
import numpy as np


def bev_iou(corners_a: np.ndarray, corners_b: np.ndarray) -> np.ndarray:
    """corners_a (N,4,2), corners_b (M,4,2) -> (N,M) oriented BEV IoU."""
    from shapely.geometry import Polygon
    if len(corners_a) == 0 or len(corners_b) == 0:
        return np.zeros((len(corners_a), len(corners_b)))
    pa = [Polygon(c).buffer(0) for c in corners_a]
    pb = [Polygon(c).buffer(0) for c in corners_b]
    area_a = np.array([p.area for p in pa])
    area_b = np.array([p.area for p in pb])
    out = np.zeros((len(pa), len(pb)))
    for i, p in enumerate(pa):
        for j, q in enumerate(pb):
            if not p.intersects(q):
                continue
            inter = p.intersection(q).area
            out[i, j] = inter / (area_a[i] + area_b[j] - inter + 1e-9)
    return out
