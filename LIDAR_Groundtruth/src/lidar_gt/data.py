"""BoreasData — one interface over pyboreas for loading a clip's frames.

Hides pyboreas' BoreasDataset/Sequence plumbing behind frame-id-keyed accessors:
points, GT boxes, lidar->image projection, ego pose, synced camera image.
Works for the labelled boreas-objects-v1 (GT available) and for arbitrary OOD
clips like the skyway drive (no GT).
"""
from __future__ import annotations
from typing import List, Optional
import numpy as np

from pyboreas import BoreasDataset
from .boxes import Boxes


class BoreasData:
    def __init__(self, root: str, seq_id: str, start_ts: Optional[int] = None,
                 end_ts: Optional[int] = None, label_folder: str = "labels_detection",
                 require_gt: bool = False, deskew: bool = True):
        self._deskew = deskew
        lo = start_ts if start_ts is not None else 0
        hi = end_ts if end_ts is not None else 9_999_999_999_999_999
        split = [[seq_id, lo, hi]]
        bd = BoreasDataset(root, split=split, labelFolder=label_folder, verbose=False)
        self.seq = bd.sequences[0]
        if require_gt:
            self.seq.filter_frames_gt()
        self.seq.synchronize_frames("lidar")
        self._lidar = self.seq.lidar_frames
        self._by_id = {str(int(f.timestamp_micro)): f for f in self._lidar}
        self._idx_by_id = {str(int(f.timestamp_micro)): i for i, f in enumerate(self._lidar)}
        self._lidar2img = self.seq.calib.P0 @ self.seq.calib.T_camera_lidar  # (3,4)

    # ---- frames -------------------------------------------------------------
    def frame_ids(self) -> List[str]:
        return [str(int(f.timestamp_micro)) for f in self._lidar]

    def __len__(self) -> int:
        return len(self._lidar)

    def has_gt(self) -> bool:
        return any(self._frame(fid).get_bounding_boxes().bbs for fid in self.frame_ids()[:5])

    def _frame(self, frame_id: str):
        return self._by_id[str(frame_id)]

    # ---- per-frame accessors ------------------------------------------------
    def points(self, frame_id: str) -> np.ndarray:
        f = self._frame(frame_id); f.load_data()
        # Deskew: a sweep spans ~0.1s, so points are smeared by ego motion. Resolve
        # them all to the filename timestamp (the sweep midpoint for boreas RT, and
        # the instant the pose/labels are keyed to). body_rate is the per-frame
        # sensor-frame twist from applanix/lidar_poses.csv (set by init_pose); when
        # the ego is momentarily still it is ~0 and this is a no-op, which is correct.
        # Gated by cfg.data.deskew: false keeps the raw distorted sweep.
        if self._deskew:
            f.remove_motion(f.body_rate, tref=f.timestamp)
        pts = f.points
        f.points = None  # free
        return pts

    def gt_boxes(self, frame_id: str) -> Boxes:
        return Boxes.from_pyboreas(self._frame(frame_id).get_bounding_boxes())

    def pose(self, frame_id: str) -> np.ndarray:
        """4x4 T_world_lidar for this frame."""
        return self._frame(frame_id).pose

    def camera_pose(self, frame_id: str) -> np.ndarray:
        """4x4 T_world_camera for the camera frame synced (by index) to this lidar
        frame — the pose at the *camera's* timestamp, not the lidar's."""
        return self.seq.camera_frames[self._idx_by_id[str(frame_id)]].pose

    def lidar2img(self, frame_id: str = None) -> np.ndarray:
        """(3,4) lidar->image projection (constant across the clip's calib)."""
        return self._lidar2img

    def lidar2img_ego(self, frame_id: str) -> np.ndarray:
        """(3,4) lidar->image that removes ego motion over the ~25ms lidar<->camera
        sync gap: instead of the static extrinsic (which assumes both sensors fired
        at one instant), lift box corners lidar->world at the lidar sweep time and
        drop them into the camera at ITS timestamp — P0 @ inv(T_world_cam) @ T_world_lidar.
        (For a rigid rig at equal times this equals the static lidar2img exactly.)"""
        Tlw = self.pose(frame_id)                       # T_world_lidar @ sweep midpoint
        Tcw = self.camera_pose(frame_id)                # T_world_camera @ camera timestamp
        return self.seq.calib.P0 @ np.linalg.inv(Tcw) @ Tlw

    def camera_image(self, frame_id: str) -> np.ndarray:
        """Image of the camera frame synced (by index) to this lidar frame."""
        idx = self._idx_by_id[str(frame_id)]
        cam = self.seq.camera_frames[idx]
        cam.load_data()
        img = cam.img
        cam.img = None
        return img
