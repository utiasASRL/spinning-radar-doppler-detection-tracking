"""BEV rendering — draw GT / predicted boxes on a radar BEV image.

Colours: green = positive GT, yellow = ignore GT, red = prediction. Used by the
CLI viz command and ad-hoc verification renders.
"""
from __future__ import annotations
import numpy as np
import cv2


def stretch(image: np.ndarray, pct: float = 99.0, normalize: bool = True) -> np.ndarray:
    """float BEV image -> 3-channel uint8. normalize=True: per-frame percentile
    contrast stretch (needed by the lidar point-COUNT panel, values >1). normalize=False:
    raw [0,1]->[0,255], faithful to the model's power input with no per-frame rescaling."""
    divisor = (np.percentile(image, pct) + 1e-6) if normalize else 1.0
    normalized = np.clip(image / divisor, 0, 1)
    return cv2.cvtColor((normalized * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def draw_boxes(canvas: np.ndarray, boxes, grid, color, line_width: int = 2, tick: bool = True) -> np.ndarray:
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


def draw_velocities(canvas, boxes, grid, color=(160, 90, 255), label_color=(192, 138, 255),
                    seconds: float = 1.0, min_speed: float = 0.5,
                    head_width_m: float = 1.2, head_length_m: float = 1.6) -> np.ndarray:
    """Draw each box's velocity as a BEV arrow (~`seconds` of travel) + km/h label,
    replicating lidar_gt.video._draw_velocity: a pink #ff5aa0 shaft with a filled,
    metric-sized head (1.2 m wide, 1.6 m long, so it doesn't scale with speed) and a
    lighter-pink #ff8ac0 km/h label centred above the tip. `length_includes_head`, so
    the tip sits at base + v*seconds. Expects radar-frame per-box velocities on
    `boxes.velocities` (e.g. MCTrack labels via RadarLabeler); no-op if absent,
    stationary boxes (< `min_speed`) skipped.
    """
    if getattr(boxes, "velocities", None) is None:
        return canvas
    p = lambda q: (int(round(float(q[0]))), int(round(float(q[1]))))  # (col,row) -> int px
    for i in range(len(boxes)):
        vx, vy = boxes.velocities[i]
        speed = float(np.hypot(vx, vy))
        if speed < min_speed:
            continue
        bx, by = boxes.boxes[i, 0], boxes.boxes[i, 1]
        tx, ty = bx + vx * seconds, by + vy * seconds            # arrow tip (length includes head)
        ux, uy = vx / speed, vy / speed                          # unit direction
        perp_x, perp_y = -uy, ux                                 # unit perpendicular
        hbx, hby = tx - ux * head_length_m, ty - uy * head_length_m           # head base (metric)
        c1 = (hbx + perp_x * head_width_m / 2, hby + perp_y * head_width_m / 2)
        c2 = (hbx - perp_x * head_width_m / 2, hby - perp_y * head_width_m / 2)
        base_px, tip_px = p(grid.metric_to_pixel(bx, by)), p(grid.metric_to_pixel(tx, ty))
        head = np.array([tip_px, p(grid.metric_to_pixel(*c1)), p(grid.metric_to_pixel(*c2))], np.int32)
        cv2.line(canvas, base_px, tip_px, color, 1, cv2.LINE_AA)              # thin shaft
        cv2.fillConvexPoly(canvas, head, color, cv2.LINE_AA)                  # filled metric head
        label = f"{speed * 3.6:.0f}"
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
        cv2.putText(canvas, label, (tip_px[0] - tw // 2, tip_px[1] - 2),     # centred, above tip
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, label_color, 1, cv2.LINE_AA)
    return canvas


def render_overlay(image, grid, gt=None, ignore=None, pred=None, normalize=True) -> np.ndarray:
    """Render a BEV with optional GT (green=pos, yellow=ignore) and pred (red). GT
    boxes carrying per-box velocities (MCTrack labels) also get pink velocity arrows.
    normalize=False renders the image raw ([0,1]->[0,255], the faithful model-input
    mapping); used for the radar power panel. Lidar point-count panels keep normalize=True."""
    canvas = stretch(image, normalize=normalize)
    if gt is not None and len(gt):
        if ignore is not None:
            draw_boxes(canvas, gt[ignore], grid, (0, 200, 255))   # ignore -> yellow
            draw_boxes(canvas, gt[~ignore], grid, (0, 255, 0))    # positive -> green
        else:
            draw_boxes(canvas, gt, grid, (0, 255, 0))
        draw_velocities(canvas, gt, grid)                         # MCTrack world velocity -> pink arrow
    if pred is not None and len(pred):
        draw_boxes(canvas, pred, grid, (0, 0, 255))               # prediction -> red
    return canvas
