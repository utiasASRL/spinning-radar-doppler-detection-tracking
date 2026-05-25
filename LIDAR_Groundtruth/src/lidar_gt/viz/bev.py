"""BEV (bird's-eye-view) plot of point cloud + 3D box footprints.

Pure matplotlib (Agg backend). Returns the rendered RGB image as a numpy array
(H, W, 3) uint8 so the compose step can stitch it next to the camera view.
"""
from __future__ import annotations

import io
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _box_corners_bev(box: np.ndarray) -> np.ndarray:
    x, y, _, dx, dy, _, yaw = box
    c, s = np.cos(yaw), np.sin(yaw)
    half = np.array([
        [ dx / 2,  dy / 2],
        [ dx / 2, -dy / 2],
        [-dx / 2, -dy / 2],
        [-dx / 2,  dy / 2],
    ])
    R = np.array([[c, -s], [s, c]])
    return half @ R.T + np.array([x, y])


def render_bev(
    points: np.ndarray,
    bboxes_3d: np.ndarray,
    scores: Optional[np.ndarray] = None,
    track_ids: Optional[Sequence[int]] = None,
    *,
    xlim: tuple = (-80, 80),
    ylim: tuple = (-80, 80),
    figsize: tuple = (10, 10),
    dpi: int = 100,
    title: str = "",
) -> np.ndarray:
    """Render BEV image. Returns (H, W, 3) uint8 RGB array."""
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.scatter(points[:, 0], points[:, 1], s=0.3, c="0.6", linewidths=0)

    for i, box in enumerate(bboxes_3d):
        corners = _box_corners_bev(np.asarray(box, dtype=np.float32))
        poly = np.vstack([corners, corners[:1]])
        color = "lime"
        ax.plot(poly[:, 0], poly[:, 1], color=color, linewidth=1.5)
        center = box[:2]
        front_mid = corners[[0, 1]].mean(axis=0)
        ax.plot([center[0], front_mid[0]], [center[1], front_mid[1]],
                color="red", linewidth=1.0)
        label_bits = []
        if track_ids is not None:
            label_bits.append(f"#{track_ids[i]}")
        if scores is not None:
            label_bits.append(f"{scores[i]:.2f}")
        if label_bits:
            ax.text(box[0], box[1], " ".join(label_bits), color="yellow",
                    fontsize=6, ha="center", va="center")

    ax.plot(0, 0, marker="x", color="red", markersize=10, mew=2)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal")
    ax.set_facecolor("black")
    ax.set_xlabel("x (forward, m)")
    ax.set_ylabel("y (left, m)")
    if title:
        ax.set_title(title, color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("white")
    ax.grid(True, color="0.2", linewidth=0.4)
    # Fixed margins (NOT tight_layout) — tight_layout reflows per-frame when
    # title text width varies (e.g. box count changes digits), causing visible
    # zoom/shift across consecutive frames in stitched videos.
    fig.subplots_adjust(left=0.08, right=0.96, top=0.93, bottom=0.08)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="black", dpi=dpi)
    plt.close(fig)
    buf.seek(0)
    import matplotlib.image as mpimg
    img = (mpimg.imread(buf) * 255).astype(np.uint8)
    if img.shape[2] == 4:
        img = img[..., :3]
    return img


def _draw_boxes(ax, boxes, color, *, track_ids=None, lw=1.5, label_prefix=""):
    for i, box in enumerate(boxes):
        corners = _box_corners_bev(np.asarray(box, dtype=np.float32))
        poly = np.vstack([corners, corners[:1]])
        ax.plot(poly[:, 0], poly[:, 1], color=color, linewidth=lw)
        center = box[:2]
        front_mid = corners[[0, 1]].mean(axis=0)
        ax.plot([center[0], front_mid[0]], [center[1], front_mid[1]],
                color=color, linewidth=lw * 0.6, alpha=0.7)
        if track_ids is not None:
            ax.text(box[0], box[1], f"{label_prefix}{track_ids[i]}", color=color,
                    fontsize=5, ha="center", va="center", alpha=0.9)


def _speed_to_color(speed: float, vmax: float = 20.0):
    """Map speed (m/s) to a plasma-ish color. 0=dark purple, vmax=yellow."""
    t = max(0.0, min(1.0, speed / max(vmax, 1e-6)))
    return plt.get_cmap("plasma")(t)


def render_bev_overlay(
    points: np.ndarray,
    *,
    gt_boxes: np.ndarray,
    gt_track_ids: Optional[Sequence[int]] = None,
    gt_vel_disp: Optional[np.ndarray] = None,   # (N,2) display-frame velocity (m/s)
    gt_speed: Optional[np.ndarray] = None,       # (N,) absolute speed (m/s)
    pred_boxes: np.ndarray = None,
    pred_track_ids: Optional[Sequence[int]] = None,
    pred_vel_disp: Optional[np.ndarray] = None,
    pred_speed: Optional[np.ndarray] = None,
    xlim: tuple = (-80, 80),
    ylim: tuple = (-80, 80),
    figsize: tuple = (11, 11),
    dpi: int = 100,
    title: str = "",
    arrow_color_mode: str = "radial_signed",  # "radial_signed" | "speed" | "radial"
    arrow_lookahead_s: float = 1.0,      # used only by "speed" mode (length=speed*this)
    vmax: float = 20.0,
    arrow_speed_cap: float = 25.0,       # cap arrow LENGTH at this m/s ("speed" mode)
    arrow_fixed_len: float = 7.0,        # fixed arrow length (m) for "radial_signed"
    radial_cap: float = 15.0,            # |radial velocity| (m/s) that saturates colour
) -> np.ndarray:
    """Single-panel BEV with GT (green) + predicted (blue) boxes overlaid.

    Velocity arrows are drawn on PREDICTED boxes only.

    arrow_color_mode:
      'radial_signed' (default) -> FIXED-length arrow pointing in the abs-velocity
            direction; colour encodes radial velocity wrt ego:
            approaching = blue (light=slow -> dark=fast),
            receding    = red  (light=slow -> dark=fast).
      'speed'  -> arrow LENGTH proportional to speed, colour by |v| (plasma).
      'radial' -> length by speed; flat blue (approach) / red (recede).
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.scatter(points[:, 0], points[:, 1], s=0.3, c="0.55", linewidths=0)

    GT_COLOR = "#00ff00"    # green
    PRED_COLOR = "#3a8cff"  # blue

    _draw_boxes(ax, gt_boxes, GT_COLOR, track_ids=gt_track_ids, lw=1.6, label_prefix="g")
    if pred_boxes is not None:
        _draw_boxes(ax, pred_boxes, PRED_COLOR, track_ids=pred_track_ids, lw=1.4, label_prefix="p")

    def _radial_color(radial):
        """radial>0 = approaching (blue, light->dark); radial<0 = receding (red)."""
        t = min(abs(radial) / max(radial_cap, 1e-6), 1.0)
        if radial >= 0:  # approaching
            light = np.array([0.62, 0.78, 1.0]); dark = np.array([0.0, 0.0, 0.55])
        else:            # receding
            light = np.array([1.0, 0.70, 0.70]); dark = np.array([0.55, 0.0, 0.0])
        return tuple((light + t * (dark - light)).tolist())

    def _draw_arrows(boxes, vel_disp, speed):
        if boxes is None or vel_disp is None or speed is None:
            return
        for i in range(boxes.shape[0]):
            v = vel_disp[i]
            sp = float(speed[i])
            if sp < 0.5:  # skip near-static (<0.5 m/s)
                continue
            cx, cy = boxes[i, 0], boxes[i, 1]
            # radial velocity wrt ego: + = approaching (toward origin), - = receding
            r_to_ego = -np.array([cx, cy], dtype=np.float64)
            r_to_ego /= (np.linalg.norm(r_to_ego) + 1e-6)
            radial = float(np.dot(v, r_to_ego))
            if arrow_color_mode == "radial_signed":
                # LENGTH proportional to speed (capped); PURE blue=approaching / red=receding.
                vn = v / (np.linalg.norm(v) + 1e-6)
                L = min(sp, arrow_speed_cap) * arrow_lookahead_s
                dx, dy = vn[0] * L, vn[1] * L
                color = "#1e64ff" if radial >= 0 else "#ff2020"  # pure blue approach / pure red recede
            elif arrow_color_mode == "radial":
                sp_len = min(sp, arrow_speed_cap); scale = sp_len / sp if sp > 1e-6 else 0
                dx, dy = v[0] * arrow_lookahead_s * scale, v[1] * arrow_lookahead_s * scale
                color = "#1e90ff" if radial > 0 else "#ff3030"
            else:  # "speed"
                sp_len = min(sp, arrow_speed_cap); scale = sp_len / sp if sp > 1e-6 else 0
                dx, dy = v[0] * arrow_lookahead_s * scale, v[1] * arrow_lookahead_s * scale
                color = _speed_to_color(sp, vmax)
            ax.annotate("", xy=(cx + dx, cy + dy), xytext=(cx, cy),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=2.0,
                                        mutation_scale=12))
            ax.text(cx + dx, cy + dy, f"{sp*3.6:.0f}", color=color,
                    fontsize=5, ha="center", va="bottom", alpha=0.95)

    # Arrows on PREDICTED boxes only (no GT arrows).
    _draw_arrows(pred_boxes, pred_vel_disp, pred_speed)

    ax.plot(0, 0, marker="x", color="red", markersize=10, mew=2)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal")
    ax.set_facecolor("black")
    ax.set_xlabel("x (forward, m)")
    ax.set_ylabel("y (left, m)")
    if title:
        ax.set_title(title, color="white", fontsize=10)
    # Legend
    ax.text(0.02, 0.985, "GT", color=GT_COLOR, transform=ax.transAxes,
            fontsize=11, va="top", weight="bold")
    ax.text(0.02, 0.955, "PRED", color=PRED_COLOR, transform=ax.transAxes,
            fontsize=11, va="top", weight="bold")
    if arrow_color_mode == "radial_signed":
        leg = "arrow: dir=motion, length=speed (km/h);  blue=approaching, red=receding"
    elif arrow_color_mode == "speed":
        leg = "arrow=abs.vel (km/h); colour=speed"
    else:
        leg = "arrow=abs.vel; blue=approach red=recede"
    ax.text(0.02, 0.925, leg, color="0.8", transform=ax.transAxes, fontsize=7, va="top")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("white")
    ax.grid(True, color="0.2", linewidth=0.4)
    fig.subplots_adjust(left=0.08, right=0.96, top=0.93, bottom=0.08)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="black", dpi=dpi)
    plt.close(fig)
    buf.seek(0)
    import matplotlib.image as mpimg
    img = (mpimg.imread(buf) * 255).astype(np.uint8)
    if img.shape[2] == 4:
        img = img[..., :3]
    return img
