"""BEV rendering — draw GT / predicted boxes on a radar BEV image.

Colours: green = positive GT, yellow = ignore GT, red = prediction. Used by the
CLI viz command and ad-hoc verification renders.
"""
from __future__ import annotations
import numpy as np
import cv2


def stretch(image: np.ndarray, pct: float = 99.0) -> np.ndarray:
    """float BEV image in [0,1] -> 3-channel uint8 with a percentile contrast stretch."""
    normalized = np.clip(image / (np.percentile(image, pct) + 1e-6), 0, 1)
    return cv2.cvtColor((normalized * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def draw_boxes(canvas: np.ndarray, boxes, grid, color, line_width: int = 1, tick: bool = True) -> np.ndarray:
    corners = boxes.corners_bev()
    for i in range(len(boxes)):
        box_corners = corners[i]
        col, row = grid.metric_to_pixel(box_corners[:, 0], box_corners[:, 1])
        cv2.polylines(canvas, [np.stack([col, row], 1).astype(np.int32)], True, color, line_width, cv2.LINE_AA)
        if tick:  # heading tick: box centre -> front-edge midpoint (corners 0,1)
            center_px = grid.metric_to_pixel(boxes.boxes[i, 0], boxes.boxes[i, 1])
            front_px = grid.metric_to_pixel(box_corners[[0, 1], 0].mean(), box_corners[[0, 1], 1].mean())
            cv2.line(canvas, (int(center_px[0]), int(center_px[1])),
                     (int(front_px[0]), int(front_px[1])), color, line_width, cv2.LINE_AA)
    return canvas


def render_overlay(image, grid, gt=None, ignore=None, pred=None) -> np.ndarray:
    """Render a BEV with optional GT (green=pos, yellow=ignore) and pred (red)."""
    canvas = stretch(image)
    if gt is not None and len(gt):
        if ignore is not None:
            draw_boxes(canvas, gt[ignore], grid, (0, 200, 255))   # ignore -> yellow
            draw_boxes(canvas, gt[~ignore], grid, (0, 255, 0))    # positive -> green
        else:
            draw_boxes(canvas, gt, grid, (0, 255, 0))
    if pred is not None and len(pred):
        draw_boxes(canvas, pred, grid, (0, 0, 255))               # prediction -> red
    return canvas
