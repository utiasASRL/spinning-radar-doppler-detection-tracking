"""Oriented BEV IoU + center-distance metrics.

We deliberately stay CPU-only (numpy + shapely) so the eval can run in any
conda env without dragging in CUDA ops. Performance is fine for ~5k frames *
~30 boxes each.

Box convention (consistent with the rest of the package):
    box = [x, y, z, dx, dy, dz, yaw]
    BEV footprint: oriented rectangle of size (dx, dy) centred at (x, y), rotated
    by yaw around the +z axis. yaw=0 means the box's local x-axis is aligned
    with the world x-axis.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

try:
    from shapely.geometry import Polygon
    _HAS_SHAPELY = True
except ImportError:
    _HAS_SHAPELY = False


def _bev_corners(boxes: np.ndarray) -> np.ndarray:
    """boxes: (N, 7) -> (N, 4, 2) BEV corners in CCW order."""
    n = boxes.shape[0]
    x, y = boxes[:, 0], boxes[:, 1]
    hx, hy = boxes[:, 3] * 0.5, boxes[:, 4] * 0.5
    yaw = boxes[:, 6]
    c, s = np.cos(yaw), np.sin(yaw)
    # local corners CCW: (+,+) (-,+) (-,-) (+,-)
    local = np.array(
        [[+1, +1], [-1, +1], [-1, -1], [+1, -1]], dtype=np.float64
    )  # (4, 2)
    out = np.zeros((n, 4, 2), dtype=np.float64)
    for i in range(n):
        lx = local[:, 0] * hx[i]
        ly = local[:, 1] * hy[i]
        out[i, :, 0] = c[i] * lx - s[i] * ly + x[i]
        out[i, :, 1] = s[i] * lx + c[i] * ly + y[i]
    return out


def bev_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise oriented BEV IoU.

    a: (N, 7), b: (M, 7)  -> iou: (N, M)
    """
    if not _HAS_SHAPELY:
        raise RuntimeError(
            "shapely is required for oriented BEV IoU. "
            "Install it in the ms3d env: `pip install shapely`."
        )
    n, m = a.shape[0], b.shape[0]
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float32)

    corners_a = _bev_corners(a)
    corners_b = _bev_corners(b)
    polys_a = [Polygon(c) for c in corners_a]
    polys_b = [Polygon(c) for c in corners_b]
    areas_a = np.array([p.area for p in polys_a])
    areas_b = np.array([p.area for p in polys_b])

    # Cheap AABB prefilter to skip pairs that obviously don't overlap.
    aabb_a = np.stack([corners_a.min(axis=1), corners_a.max(axis=1)], axis=1)  # (N, 2, 2)
    aabb_b = np.stack([corners_b.min(axis=1), corners_b.max(axis=1)], axis=1)  # (M, 2, 2)

    out = np.zeros((n, m), dtype=np.float32)
    for i in range(n):
        amin = aabb_a[i, 0]; amax = aabb_a[i, 1]
        # vectorized prefilter for row i
        sep = (amax[0] < aabb_b[:, 0, 0]) | (amax[1] < aabb_b[:, 0, 1]) | \
              (amin[0] > aabb_b[:, 1, 0]) | (amin[1] > aabb_b[:, 1, 1])
        for j in np.flatnonzero(~sep):
            inter = polys_a[i].intersection(polys_b[j]).area
            if inter <= 0:
                continue
            union = areas_a[i] + areas_b[j] - inter
            out[i, j] = inter / union if union > 0 else 0.0
    return out


def center_distance_2d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise 2D centre distance (BEV plane) in metres.

    a: (N, 7), b: (M, 7) -> dist: (N, M)
    """
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)
    da = a[:, :2][:, None, :]   # (N, 1, 2)
    db = b[:, :2][None, :, :]   # (1, M, 2)
    return np.linalg.norm(da - db, axis=-1).astype(np.float32)


def box_range(boxes: np.ndarray) -> np.ndarray:
    """2D distance from ego (origin) for each box. (N, 7) -> (N,)."""
    return np.linalg.norm(boxes[:, :2], axis=1) if boxes.shape[0] > 0 \
        else np.zeros(0, dtype=np.float32)
