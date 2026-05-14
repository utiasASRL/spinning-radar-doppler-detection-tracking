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
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="black", dpi=dpi)
    plt.close(fig)
    buf.seek(0)
    import matplotlib.image as mpimg
    img = (mpimg.imread(buf) * 255).astype(np.uint8)
    if img.shape[2] == 4:
        img = img[..., :3]
    return img
