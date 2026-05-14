"""Project 3D bboxes (lidar frame) onto a camera image given a 4x4 lidar2img.

Standalone — does not depend on mmcv/Det3DLocalVisualizer (those couple us to
mmdet3d's full stack). We compute the 8 corners of each box, project, and draw
12 edges with cv2. This makes the viz independent of mmdet3d versioning.
"""
from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np


# Edge connections for an 8-corner 3D box ordered as below:
#   4 -------- 5
#  /|         /|
# 7 -------- 6 |
# | |        | |
# | 0 -------|-1
# |/         |/
# 3 -------- 2
_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),  # bottom face
    (4, 5), (5, 6), (6, 7), (7, 4),  # top face
    (0, 4), (1, 5), (2, 6), (3, 7),  # verticals
)
# Front face (corners 0,1,5,4) drawn thicker so heading is visible.
_FRONT_FACE = ((0, 1), (1, 5), (5, 4), (4, 0))


def _box_corners_3d(box: np.ndarray) -> np.ndarray:
    """7-DoF box -> (8, 3) corners in lidar frame."""
    x, y, z, dx, dy, dz, yaw = box
    c, s = np.cos(yaw), np.sin(yaw)
    # Corners 0..3 = bottom (z=-dz/2), 4..7 = top (z=+dz/2).
    # Front face (towards +x in box local) = corners 0,1,5,4.
    local = np.array([
        [ dx / 2, -dy / 2, -dz / 2],
        [ dx / 2,  dy / 2, -dz / 2],
        [-dx / 2,  dy / 2, -dz / 2],
        [-dx / 2, -dy / 2, -dz / 2],
        [ dx / 2, -dy / 2,  dz / 2],
        [ dx / 2,  dy / 2,  dz / 2],
        [-dx / 2,  dy / 2,  dz / 2],
        [-dx / 2, -dy / 2,  dz / 2],
    ])
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return local @ R.T + np.array([x, y, z])


def _project(points_3d: np.ndarray, lidar2img: np.ndarray) -> np.ndarray:
    """(N, 3) lidar coords -> (N, 3) [u, v, depth] image coords."""
    N = points_3d.shape[0]
    homog = np.concatenate([points_3d, np.ones((N, 1))], axis=1)  # (N, 4)
    proj = homog @ lidar2img.T  # (N, 4)
    depth = proj[:, 2]
    u = proj[:, 0] / np.clip(depth, 1e-6, None)
    v = proj[:, 1] / np.clip(depth, 1e-6, None)
    return np.stack([u, v, depth], axis=1)


def render_projection(
    image_bgr: np.ndarray,
    bboxes_3d: np.ndarray,
    lidar2img: np.ndarray,
    scores: Optional[np.ndarray] = None,
    track_ids: Optional[Sequence[int]] = None,
    color=(0, 255, 0),
    front_color=(0, 200, 255),
    line_width: int = 2,
) -> np.ndarray:
    """Draw 3D boxes on a BGR image. Returns a new BGR image (does not modify input)."""
    out = image_bgr.copy()
    h, w = out.shape[:2]
    for i, box in enumerate(np.asarray(bboxes_3d, dtype=np.float32)):
        corners = _box_corners_3d(box)             # (8, 3) lidar
        proj = _project(corners, lidar2img)        # (8, 3) [u, v, depth]
        # Skip if every corner is behind the camera.
        if (proj[:, 2] <= 0.5).all():
            continue
        uv = proj[:, :2].astype(np.int32)

        for a, b in _EDGES:
            if proj[a, 2] <= 0.5 or proj[b, 2] <= 0.5:
                continue
            cv2.line(out, tuple(uv[a]), tuple(uv[b]), color, line_width, cv2.LINE_AA)
        for a, b in _FRONT_FACE:
            if proj[a, 2] <= 0.5 or proj[b, 2] <= 0.5:
                continue
            cv2.line(out, tuple(uv[a]), tuple(uv[b]), front_color, line_width + 1, cv2.LINE_AA)

        # Label near the highest visible corner.
        visible_idx = np.where(proj[:, 2] > 0.5)[0]
        if len(visible_idx) == 0:
            continue
        top_corner = visible_idx[np.argmin(uv[visible_idx, 1])]
        cx, cy = int(uv[top_corner, 0]), int(uv[top_corner, 1])
        if 0 <= cx < w and 0 <= cy < h:
            label_bits = []
            if track_ids is not None:
                label_bits.append(f"#{track_ids[i]}")
            if scores is not None:
                label_bits.append(f"{scores[i]:.2f}")
            if label_bits:
                cv2.putText(out, " ".join(label_bits), (cx, max(cy - 5, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
    return out
