"""Side-by-side composer: camera view | BEV view -> single image.

Both inputs may have different resolutions; we resize both to a common height
and concatenate horizontally. Useful for video frames.
"""
from __future__ import annotations

import cv2
import numpy as np


def compose_side_by_side(
    camera_bgr: np.ndarray,
    bev_rgb: np.ndarray,
    *,
    target_height: int = 1024,
    camera_max_width: int | None = None,
    pad_color=(0, 0, 0),
) -> np.ndarray:
    """Return BGR image, height == target_height, camera on left, BEV on right."""
    bev_bgr = cv2.cvtColor(bev_rgb, cv2.COLOR_RGB2BGR)

    def _resize_to_h(img: np.ndarray, h: int, max_w: int | None = None) -> np.ndarray:
        ih, iw = img.shape[:2]
        scale = h / ih
        new_w = int(round(iw * scale))
        out = cv2.resize(img, (new_w, h), interpolation=cv2.INTER_AREA)
        if max_w and new_w > max_w:
            out = cv2.resize(out, (max_w, h), interpolation=cv2.INTER_AREA)
        return out

    cam = _resize_to_h(camera_bgr, target_height, camera_max_width)
    bev = _resize_to_h(bev_bgr, target_height)
    return np.concatenate([cam, bev], axis=1)
