"""TransferVideo — side-by-side BEV video of the transfer stage's radar labels.

    left:  deskewed lidar cloud (nearest lidar frame) mapped into the radar frame,
           with the SAME frame's CT_TRACK lidar boxes — self-consistent, so boxes
           sit on the lidar cars and the panel validates the SOURCE labels
    right: raw radar power BEV with the transfer stage's per-azimuth re-timed
           boxes — validates the TRANSFERRED labels against the returns

(The two panels intentionally show each label set at its OWN time: a fast mover
sits up to ~9 m apart between panels — that gap IS the re-timing.)

The UI is the lidarframe export video's, built from the same pieces: matplotlib
BEV on black, gray points, ``Boxes.render_bev`` id-coloured boxes with id labels,
pink 1-second velocity arrows with km/h labels, red ego cross, white ticks and
``<ts> (N boxes)`` titles.

Rendering a full route is wasteful — almost all of it is uneventful — so
``pick_segments`` samples a few short windows: some spread evenly across the
clip, some on the densest traffic (most boxes/frame), some at the highest ego
speed, unioned and time-ordered (the export stage's sample_segments, plus the
ego-speed criterion).

CLI (radar env):  python -m radar_det.cli transfer_video --root ... --seq ...
                  --csv <transfer radar csv> --src-csv <CT_TRACK lidar csv> --out ...
"""
from __future__ import annotations
import csv
import io
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lidar_gt.boxes import Boxes
from lidar_gt.data import BoreasData
from lidar_gt.util.transforms import transform_points
from ..data.bev import BevGrid
from ..data.labels import _boxes_to_frame
from ..data.radar import RadarClip


def _read_csv(path: str) -> Dict[str, list]:
    """Label CSV -> {frame: [(tid, x, y, z, l, w, h, yaw_ccw, score, vx, vy)]}.
    Handles both the transfer radar CSV (track_id=-1 marker rows -> empty frame)
    and the CT_TRACK lidar CSV; the stored yaw is boreas-style (phi_ol) and is
    negated to the CCW heading `Boxes` expects here."""
    out: Dict[str, list] = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            tid = int(row["track_id"])
            if tid < 0:
                out.setdefault(row["frame"], [])
                continue
            out.setdefault(row["frame"], []).append(
                (tid, *(float(row[c]) for c in ("x", "y", "z", "l", "w", "h")),
                 -float(row["yaw"]), float(row["score"]),
                 float(row["vx"]), float(row["vy"])))
    return out


def _to_boxes(rows: list) -> Boxes:
    """CSV rows -> `Boxes` (CCW yaw) with per-box [vx, vy] velocities attached."""
    if not rows:
        return Boxes.empty()
    arr = np.array([[r[1], r[2], r[3], r[4], r[5], r[6], r[7]] for r in rows])
    return Boxes(arr, scores=[r[8] for r in rows], labels=["Vehicle"] * len(rows),
                 track_ids=[r[0] for r in rows], velocities=[[r[9], r[10]] for r in rows])


def pick_segments(frame_ids: List[str], counts: List[int], ego_speed: List[float],
                  n_even: int = 2, n_dense: int = 2, n_fast: int = 2,
                  seg_len: int = 40) -> List[str]:
    """A few seg_len windows: n_even spread evenly, n_dense on the most boxes,
    n_fast on the highest ego speed. Same-criterion picks stay 3*seg_len apart
    (a burst usually outlasts one window); overlaps are unioned, order kept."""
    n = len(frame_ids)
    total = n_even + n_dense + n_fast
    if total <= 0 or seg_len <= 0 or n <= total * seg_len:
        return frame_ids

    def windowed(vals):
        cum = np.concatenate([[0.0], np.cumsum(vals)])
        return cum[seg_len:] - cum[:-seg_len]          # sum over [i, i+seg_len)

    starts: List[int] = []

    def far_enough(s, gap):
        return all(abs(s - t) >= gap for t in starts)

    for vals, k in ((windowed(counts), n_dense), (windowed(ego_speed), n_fast)):
        taken = 0
        for s in np.argsort(-vals):
            if taken >= k:
                break
            if far_enough(int(s), 3 * seg_len):
                starts.append(int(s))
                taken += 1
    for i in range(n_even):
        s = int((i + 0.5) * (n - seg_len) / max(n_even, 1))
        if far_enough(s, seg_len):
            starts.append(s)

    keep = sorted({i for s in starts for i in range(s, min(s + seg_len, n))})
    return [frame_ids[i] for i in keep]


class TransferVideo:
    def __init__(self, clip: RadarClip, lidar: BoreasData, grid: BevGrid,
                 radar_labels: Dict[str, list], lidar_labels: Dict[str, list],
                 fps: int = 4, dpi: int = 150, id_fontsize: float = 5):
        self.clip, self.lidar, self.grid = clip, lidar, grid
        self.radar_labels, self.lidar_labels = radar_labels, lidar_labels
        self.fps, self.dpi, self.id_fontsize = fps, dpi, id_fontsize
        self._lidar_ts = np.array([int(f) for f in lidar.frame_ids()], dtype=np.int64)

    # ---- the lidarframe-video UI, per panel ---------------------------------
    def _velocity_arrows(self, ax, boxes: Boxes, seconds: float = 1.0, min_speed: float = 0.5):
        """VideoBuilder._draw_velocity's exact style; velocities are already in the
        panel (radar) frame here, so no ego-pose rotation is needed."""
        if boxes.velocities is None:
            return
        for i in range(len(boxes)):
            speed = float(np.hypot(*boxes.velocities[i]))
            if speed < min_speed:
                continue
            vx, vy = boxes.velocities[i]
            x, y = boxes.boxes[i, 0], boxes.boxes[i, 1]
            ax.arrow(x, y, vx * seconds, vy * seconds, head_width=1.2, head_length=1.6,
                     fc="#ff5aa0", ec="#ff5aa0", length_includes_head=True,
                     linewidth=1.0, zorder=5)
            ax.text(x + vx * seconds, y + vy * seconds, f"{speed * 3.6:.0f}",
                    color="#ff8ac0", fontsize=4, ha="center", va="bottom", zorder=5)

    def _style(self, ax, title: str):
        lim = self.grid.range_m
        ax.plot(0, 0, marker="x", color="red", markersize=8, mew=2)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_aspect("equal"); ax.set_facecolor("black")
        ax.set_title(title, color="white", fontsize=9)
        ax.tick_params(colors="white")

    def _in_range(self, boxes: Boxes) -> Boxes:
        """Keep only boxes the transfer stage would keep, so both panels show — and
        count — the same population.

        transfer_frame crops on the box CENTRE with max(|x|,|y|) > range_m (a square,
        matching the radar BEV grid). The radar labels are therefore already cropped,
        but the lidar labels come straight from CT_TRACK and are not: a track stays in
        the lidar panel far beyond the boundary (track 7765 on 12-26 runs to 93 m while
        its radar counterpart stops at 72.6 m), and the two "N boxes" counters end up
        measuring different populations.
        """
        if not len(boxes):
            return boxes
        keep = np.max(np.abs(boxes.boxes[:, :2]), axis=1) <= self.grid.range_m
        return boxes[keep]

    def _lidar_panel(self, ax, radar_fid: str, lidar_ts: int):
        pts = self.lidar.points(str(lidar_ts))[:, :3]
        T = np.linalg.inv(self.clip.pose(radar_fid)) @ \
            np.asarray(self.lidar.pose(str(lidar_ts)), dtype=np.float64)
        pts = transform_points(T, pts)
        ax.scatter(pts[:, 0], pts[:, 1], s=0.2, c="0.55", linewidths=0)
        boxes = _to_boxes(self.lidar_labels.get(str(lidar_ts), []))
        if len(boxes):
            vel = boxes.velocities                     # lidar-frame [vx, vy]
            boxes = _boxes_to_frame(boxes, T)          # reflection-safe yaw mapping
            v3 = np.concatenate([vel, np.zeros((len(vel), 1))], axis=1)
            boxes.velocities = (T[:3, :3] @ v3.T).T[:, :2]
            boxes = self._in_range(boxes)              # crop AFTER the transform
        if len(boxes):
            boxes.render_bev(ax, label_ids=True, id_fontsize=self.id_fontsize,
                             color_by_id=True)
            self._velocity_arrows(ax, boxes)
        self._style(ax, f"lidar {lidar_ts} ({len(boxes)} boxes)")

    def _radar_panel(self, ax, radar_fid: str):
        power = self.clip.bev_image(radar_fid)         # raw [0, 1], the model's input
        # cart rows run +x (fwd) top->down, cols +y: re-index to imshow's
        # x-right / y-up metric axes so boxes and points share the plot frame
        ax.imshow(power.T[:, ::-1], origin="lower", cmap="gray", vmin=0.0, vmax=1.0,
                  extent=(-self.grid.range_m, self.grid.range_m,
                          -self.grid.range_m, self.grid.range_m))
        boxes = _to_boxes(self.radar_labels.get(radar_fid, []))
        if len(boxes):
            boxes.render_bev(ax, label_ids=True, id_fontsize=self.id_fontsize,
                             color_by_id=True)
            self._velocity_arrows(ax, boxes)
        self._style(ax, f"radar {radar_fid} ({len(boxes)} boxes)")

    def render_frame(self, radar_fid: str) -> np.ndarray:
        lidar_ts = int(self._lidar_ts[np.abs(self._lidar_ts - int(radar_fid)).argmin()])
        fig, axes = plt.subplots(1, 2, figsize=(16, 8), dpi=self.dpi)
        self._lidar_panel(axes[0], radar_fid, lidar_ts)
        self._radar_panel(axes[1], radar_fid)
        fig.subplots_adjust(left=0.05, right=0.98, top=0.94, bottom=0.06, wspace=0.12)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="black")
        plt.close(fig)
        buf.seek(0)
        return cv2.imdecode(np.frombuffer(buf.read(), np.uint8), cv2.IMREAD_COLOR)

    def build(self, radar_fids: List[str], out_path: str) -> str:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            for i, fid in enumerate(radar_fids):
                cv2.imwrite(f"{td}/{i:06d}.jpg", self.render_frame(fid))
                if (i + 1) % 50 == 0:
                    print(f"[transfer_video] {i + 1}/{len(radar_fids)} frames", flush=True)
            subprocess.run(["ffmpeg", "-y", "-framerate", str(self.fps), "-i",
                            f"{td}/%06d.jpg", "-pix_fmt", "yuv420p", "-c:v", "libx264",
                            "-crf", "20", str(out_path)], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return str(out_path)


def run_transfer_video(root: str, seq: str, radar_csv: str, src_csv: str, out: str,
                       range_m: float = 75.2, size: int = 1024, fps: int = 4,
                       n_even: int = 2, n_dense: int = 2, n_fast: int = 2,
                       seg_len: int = 40, dpi: int = 150, full: bool = False) -> str:
    grid = BevGrid(range_m=range_m, size=size)
    clip = RadarClip(root, seq, grid)
    lidar = BoreasData(root, seq)
    radar_labels = _read_csv(radar_csv)
    lidar_labels = _read_csv(src_csv)

    fids = [f for f in clip.frame_ids() if f in radar_labels]   # labelled frames only
    if full:
        # every frame of the labelled span, box-less ones included (they are absent
        # from the CSV): the mp4 is the continuous route. Only the few scans outside
        # the lidar clip (never labelled) stay excluded.
        lo, hi = int(fids[0]), int(fids[-1])
        picked = [f for f in clip.frame_ids() if lo <= int(f) <= hi]
        print(f"[transfer_video] full route: {len(picked)} radar frames", flush=True)
    else:
        counts = [len(radar_labels[f]) for f in fids]
        speed = [float(np.hypot(*clip.ego_velocity(f))) for f in fids]
        picked = pick_segments(fids, counts, speed, n_even, n_dense, n_fast, seg_len)
        print(f"[transfer_video] {len(picked)}/{len(fids)} radar frames "
              f"({n_even} even + {n_dense} dense + {n_fast} fast x {seg_len})", flush=True)

    video = TransferVideo(clip, lidar, grid, radar_labels, lidar_labels, fps=fps, dpi=dpi)
    path = video.build(picked, out)
    print(f"[transfer_video] wrote {path}", flush=True)
    return path
