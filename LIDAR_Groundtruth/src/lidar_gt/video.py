"""VideoBuilder — render labelled frames (camera projection + BEV) into an mp4.

Consumes the common {frame_id: Boxes} labels + a BoreasData for points/calib/
camera, and stitches per-frame panels with ffmpeg. Camera boxes use the canonical
projection; BEV uses Boxes.render_bev (correct yaw).
"""
from __future__ import annotations
import io
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Sequence, Optional
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .boxes import Boxes, id_color
from .data import BoreasData
from .util.transforms import rot_z

# 12 edges of the 8 corners produced by Boxes.corners_3d (bottom 0-3, top 4-7)
_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
          (0, 4), (1, 5), (2, 6), (3, 7)]
# the +x (front) face: bottom-front 0,1 and top-front 4,5
_FRONT_EDGES = [(0, 1), (1, 5), (5, 4), (4, 0)]


class VideoBuilder:
    def __init__(self, data: BoreasData, fps: int = 10, bev_lim: float = 80.0,
                 score_thr: float = 0.3, panels: Sequence[str] = ("camera", "bev"),
                 box_color=(0, 255, 0), classes: Sequence[str] = None,
                 front_color=None, show_score: bool = False, rotate_deg: float = 0.0,
                 show_velocity: bool = False, color_by_id: bool = False,
                 ego_comp_camera: bool = False, bev_dpi: int = 100, id_fontsize: float = 5,
                 velocity_frame: str = "world", hide_ids: bool = False):
        self.data, self.fps, self.bev_lim = data, fps, bev_lim
        self.bev_dpi, self.id_fontsize = bev_dpi, id_fontsize   # BEV render resolution + track-id label size
        self.velocity_frame = velocity_frame                   # "world" (rotate via ego pose) or "lidar" (draw as-is)
        self.hide_ids = hide_ids                               # suppress the BEV track-id labels
        self.score_thr, self.panels, self.box_color = score_thr, tuple(panels), box_color
        self.classes = tuple(classes) if classes else None   # render only these classes (None=all)
        # opt-in: distinct front-face color (cv2 BGR for camera) + per-box score text
        self.front_color, self.show_score = front_color, show_score
        # opt-in: BEV per-box world-velocity arrows (needs Boxes.velocities, e.g. MCTrack labels)
        self.show_velocity = show_velocity
        # opt-in: color each box by its persistent track_id (needs Boxes.track_ids, e.g. MCTrack)
        self.color_by_id = color_by_id
        # opt-in: cancel ego motion over the lidar<->camera sync gap in the camera projection
        self.ego_comp_camera = ego_comp_camera
        # show the BEV in the vehicle-aligned (rotated) frame; camera stays lidar-frame
        # (calib is lidar-frame) and labels arrive un-rotated, so we re-apply +deg here.
        self.rotate_deg = rotate_deg

    def _draw_proj(self, img, boxes: Boxes, color, P, front_color=None, show_score=False):
        W = img.shape[1]
        for i, uvw in enumerate(boxes.project_to_image(P)):
            d = uvw[:, 2]
            if (d <= 0.1).any():                      # any corner behind/at camera -> skip box
                continue
            uv = uvw[:, :2] / d[:, None]
            if not np.isfinite(uv).all():
                continue
            uv = np.clip(uv, -2 * W, 2 * W).round().astype(int)
            c = color                                 # per-id color overrides the fixed box color
            fc = front_color
            if self.color_by_id and boxes.track_ids[i] >= 0:
                cr, cg, cb = id_color(boxes.track_ids[i])
                c = (int(cb * 255), int(cg * 255), int(cr * 255))   # cv2 is BGR
                fc = None                             # whole box is the id color, no front overlay
            for a, b in _EDGES:
                cv2.line(img, (int(uv[a, 0]), int(uv[a, 1])),
                         (int(uv[b, 0]), int(uv[b, 1])), c, 2, cv2.LINE_AA)
            if fc is not None:                        # overdraw the front (+x) face
                for a, b in _FRONT_EDGES:
                    cv2.line(img, (int(uv[a, 0]), int(uv[a, 1])),
                             (int(uv[b, 0]), int(uv[b, 1])), fc, 2, cv2.LINE_AA)
            if show_score and i < len(boxes.scores):
                cv2.putText(img, f"{boxes.scores[i]:.2f}", (int(uv[4, 0]), int(uv[4, 1]) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)

    def _camera_panel(self, frame_id, boxes, gt_boxes=None) -> np.ndarray:
        # pyboreas hands back RGB (it BGR2RGBs after imread), but everything below —
        # cv2's draw calls and VideoWriter — works in BGR, so without this the red and
        # blue channels come out swapped in the video (blue sky rendered orange).
        img = cv2.cvtColor(self.data.camera_image(frame_id), cv2.COLOR_RGB2BGR)
        # ego_comp_camera: project via world at the two sensors' own timestamps to
        # cancel ego motion over the lidar<->camera sync gap; else the static extrinsic.
        P = (self.data.lidar2img_ego(frame_id) if self.ego_comp_camera
             else self.data.lidar2img())
        if gt_boxes is not None:
            self._draw_proj(img, gt_boxes, (0, 255, 0), P)        # GT green
            self._draw_proj(img, boxes, (255, 140, 58), P,        # pred blue (BGR)
                            front_color=self.front_color, show_score=self.show_score)
        else:
            self._draw_proj(img, boxes, self.box_color, P,
                            front_color=self.front_color, show_score=self.show_score)
        return img

    def _draw_velocity(self, ax, boxes: Boxes, frame_id, seconds: float = 1.0, min_speed: float = 0.5):
        """Draw each box's velocity as a BEV arrow (~`seconds` of travel) with a km/h label.
        ``boxes`` are in the BEV (rotated-lidar) frame. Their ``velocities`` are either
        world-frame (velocity_frame="world": rotate in via the ego pose,
        v_bev = R(rotate_deg) . R_lidar_world . v_world) or already lidar-frame
        (velocity_frame="lidar": only re-apply the BEV rotation). Stationary boxes skipped."""
        if boxes.velocities is None or len(boxes) == 0:
            return
        if self.velocity_frame == "lidar":                        # already lidar-frame
            Rb = rot_z(self.rotate_deg)[:2, :2]
        else:                                                     # world-frame -> BEV via ego pose
            R_lw = self.data.pose(frame_id)[:3, :3].T             # world -> lidar rotation
            Rb = rot_z(self.rotate_deg)[:2, :2] @ R_lw[:2, :2]
        for i in range(len(boxes)):
            speed = float(np.hypot(*boxes.velocities[i]))
            if speed < min_speed:                                 # skip parked/stationary (no clutter)
                continue
            vb = Rb @ boxes.velocities[i]
            x, y = boxes.boxes[i, 0], boxes.boxes[i, 1]
            ax.arrow(x, y, vb[0] * seconds, vb[1] * seconds, head_width=1.2, head_length=1.6,
                     fc="#ff5aa0", ec="#ff5aa0", length_includes_head=True, linewidth=1.0, zorder=5)
            ax.text(x + vb[0] * seconds, y + vb[1] * seconds, f"{speed * 3.6:.0f}", color="#ff8ac0",
                    fontsize=4, ha="center", va="bottom", zorder=5)

    def _bev_panel(self, frame_id, boxes, gt_boxes=None) -> np.ndarray:
        pts = self.data.points(frame_id)
        if self.rotate_deg:                                  # vehicle-aligned BEV
            T = rot_z(self.rotate_deg)
            pts = pts.copy(); pts[:, :2] = pts[:, :2] @ T[:2, :2].T
            boxes = boxes.transform(T)
            if gt_boxes is not None:
                gt_boxes = gt_boxes.transform(T)
        fig, ax = plt.subplots(figsize=(8, 8), dpi=self.bev_dpi)
        ax.scatter(pts[:, 0], pts[:, 1], s=0.2, c="0.55", linewidths=0)
        if gt_boxes is not None:
            gt_boxes.render_bev(ax, color="#00ff00")              # GT green
            boxes.render_bev(ax, color="#3a8cff", label_ids=not self.hide_ids, id_fontsize=self.id_fontsize,
                             draw_score=self.show_score, color_by_id=self.color_by_id)  # pred blue (no yellow front in BEV)
            ax.text(0.02, 0.985, "GT", color="#00ff00", transform=ax.transAxes, va="top", weight="bold")
            ax.text(0.02, 0.95, "PRED", color="#3a8cff", transform=ax.transAxes, va="top", weight="bold")
        else:
            boxes.render_bev(ax, color="#00ff00", label_ids=not self.hide_ids, id_fontsize=self.id_fontsize,
                             draw_score=self.show_score, color_by_id=self.color_by_id)  # no yellow front in BEV
        if self.show_velocity:
            self._draw_velocity(ax, boxes, frame_id)
        ax.plot(0, 0, marker="x", color="red", markersize=8, mew=2)
        ax.set_xlim(-self.bev_lim, self.bev_lim); ax.set_ylim(-self.bev_lim, self.bev_lim)
        ax.set_aspect("equal"); ax.set_facecolor("black")
        ax.set_title(f"{frame_id} ({len(boxes)} boxes)", color="white", fontsize=9)
        ax.tick_params(colors="white")
        fig.subplots_adjust(left=0.08, right=0.96, top=0.94, bottom=0.06)
        buf = io.BytesIO(); fig.savefig(buf, format="png", facecolor="black"); plt.close(fig)
        buf.seek(0)
        return cv2.imdecode(np.frombuffer(buf.read(), np.uint8), cv2.IMREAD_COLOR)

    def render_frame(self, frame_id: str, boxes: Boxes, gt_boxes: Boxes = None) -> np.ndarray:
        boxes = boxes.filter_by_score(self.score_thr)
        if self.classes:
            boxes = boxes.filter_by_class(self.classes)
            if gt_boxes is not None:
                gt_boxes = gt_boxes.filter_by_class(self.classes)
        imgs = []
        if "camera" in self.panels:
            imgs.append(self._camera_panel(frame_id, boxes, gt_boxes))
        if "bev" in self.panels:
            imgs.append(self._bev_panel(frame_id, boxes, gt_boxes))
        h = min(im.shape[0] for im in imgs)
        imgs = [cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h)) for im in imgs]
        return np.concatenate(imgs, axis=1) if len(imgs) > 1 else imgs[0]

    def build(self, labels: Dict[str, Boxes], out_path: str,
              frame_ids: Optional[Sequence[str]] = None,
              gt: Optional[Dict[str, Boxes]] = None) -> str:
        fids = list(frame_ids) if frame_ids is not None else sorted(labels, key=int)
        out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            for i, fid in enumerate(fids):
                gtb = gt.get(fid) if gt else None
                frame = self.render_frame(fid, labels.get(fid, Boxes.empty()), gtb)
                cv2.imwrite(f"{td}/{i:06d}.jpg", frame)
                if (i + 1) % 200 == 0:
                    print(f"[video] {i + 1}/{len(fids)} frames", flush=True)
            subprocess.run(["ffmpeg", "-y", "-framerate", str(self.fps), "-i", f"{td}/%06d.jpg",
                            "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "20", str(out_path)],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return str(out_path)
