"""TwoPanelVideo — side-by-side BEV video: lidar (left) + radar (right).

Driven by radar frames; each radar frame is paired with its timestamp-synced lidar
frame (the same nearest-GT sync RadarLabeler already uses). Two modes:

  - gt:    both panels show the MS3D pseudo-GT (green = positive, yellow = ignore),
           lidar in its own (vehicle-aligned) frame, radar in the radar frame.
  - infer: same, plus the radar panel overlays the model's predictions (red).

The lidar panel reuses lidar_gt (BoreasData deskewed points + the ps_dict Boxes)
rasterised onto the SAME BevGrid as the radar panel, so both panels share the
+/-range_m extent and the one box-drawing path (viz.bev.render_overlay). Frames are
stitched with ffmpeg.
"""
from __future__ import annotations
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import cv2
import torch

from lidar_gt.data import BoreasData
from lidar_gt.util.transforms import transform_points
from .bev import render_overlay

# legend swatches, drawn bottom-left of the stitched frame (cv2 BGR)
_LEGEND = [("GT", (0, 255, 0)), ("ignore", (0, 200, 255)), ("pred", (0, 0, 255))]


class TwoPanelVideo:
    def __init__(self, clip, labeler, grid, lidar: BoreasData, *,
                 fps: int = 10, score_thr: float = 0.3, model=None, device: str = None):
        self.clip, self.labeler, self.grid, self.lidar = clip, labeler, grid, lidar
        self.fps, self.score_thr = fps, float(score_thr)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval() if model is not None else None
        # lidar sync from the clip's own pyboreas sequence (labeler-agnostic: the CSV
        # labeler carries no lidar timestamps/poses). Needs a full RadarClip (data.full_clip).
        frames = clip.seq.lidar_frames
        self._lidar_ts = np.array(sorted(int(f.timestamp_micro) for f in frames), dtype=np.int64)
        self._lidar_pose = {int(f.timestamp_micro): np.asarray(f.pose, dtype=np.float64) for f in frames}

    def _nearest_lidar_ts(self, radar_ts: int) -> int:
        insert = int(np.searchsorted(self._lidar_ts, radar_ts))
        candidates = [i for i in (insert - 1, insert) if 0 <= i < len(self._lidar_ts)]
        return int(self._lidar_ts[min(candidates, key=lambda i: abs(int(self._lidar_ts[i]) - radar_ts))])

    # ---- per-panel BEV images ----------------------------------------------
    def _lidar_bev(self, radar_frame_id: str, lidar_ts: int) -> np.ndarray:
        """Deskewed lidar points mapped into the radar frame (the SAME world-pose SE3
        the labeler uses for the GT), rasterised to the shared BEV grid. The radar<-lidar
        map is a reflection (z-flip), so a pure rotation here would mirror the scene --
        the full transform keeps the lidar panel aligned with the radar panel and GT."""
        pts = self.lidar.points(str(lidar_ts))[:, :3]
        T_radar_lidar = np.linalg.inv(self.clip.pose(radar_frame_id)) @ self._lidar_pose[lidar_ts]
        pts = transform_points(T_radar_lidar, pts)[:, :2]
        col, row = self.grid.metric_to_pixel(pts[:, 0], pts[:, 1])
        image = np.zeros((self.grid.size, self.grid.size), np.float32)
        col, row = np.round(col).astype(int), np.round(row).astype(int)
        inside = (col >= 0) & (col < self.grid.size) & (row >= 0) & (row < self.grid.size)
        np.add.at(image, (row[inside], col[inside]), 1.0)
        return image

    # ---- frame assembly -----------------------------------------------------
    def render_frame(self, radar_frame_id: str) -> np.ndarray:
        # right: radar BEV + radar-frame GT (+ predictions in infer mode). image() gives
        # (C,H,W): channel 0 is power (shown); doppler channels, if any, feed the model.
        stack = self.clip.image(radar_frame_id)
        radar_image = stack[0]
        gt_r, ignore_r = self.labeler.boxes_for_radar(radar_frame_id)
        pred = None
        if self.model is not None:
            tensor = torch.from_numpy(stack)[None]
            pred = self.model.predict(tensor, score_thr=self.score_thr)[0]
        right = render_overlay(radar_image, self.grid, gt_r, ignore_r, pred, normalize=False)

        # left: matched lidar cloud mapped into the radar frame + the same GT (no preds)
        lidar_ts = self._nearest_lidar_ts(int(radar_frame_id))
        left = render_overlay(self._lidar_bev(radar_frame_id, lidar_ts), self.grid, gt_r, ignore_r)
        self._title(left, "LIDAR BEV (in radar frame)", f"{(~ignore_r).sum()} GT")
        right_note = f"{(~ignore_r).sum()} GT" + (f" | {len(pred)} pred" if pred is not None else "")
        self._title(right, f"RADAR BEV  {radar_frame_id}", right_note)
        frame = np.concatenate([left, right], axis=1)
        self._legend(frame)
        return frame

    @staticmethod
    def _title(panel: np.ndarray, title: str, note: str):
        cv2.putText(panel, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(panel, note, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    @staticmethod
    def _legend(frame: np.ndarray):
        y = frame.shape[0] - 18
        x = 12
        for name, color in _LEGEND:
            cv2.rectangle(frame, (x, y - 12), (x + 16, y + 2), color, -1)
            cv2.putText(frame, name, (x + 22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            x += 40 + 12 * len(name)

    # ---- build --------------------------------------------------------------
    def build(self, radar_frame_ids, out_path: str) -> str:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            for i, frame_id in enumerate(radar_frame_ids):
                cv2.imwrite(f"{td}/{i:06d}.jpg", self.render_frame(frame_id))
            subprocess.run(["ffmpeg", "-y", "-framerate", str(self.fps), "-i", f"{td}/%06d.jpg",
                            "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "20", str(out_path)],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return str(out_path)
