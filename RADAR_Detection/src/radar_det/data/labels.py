"""RadarLabeler — map lidar-frame MS3D pseudo-GT into per-radar-frame Boxes.

`final_ps_dict.pkl` is keyed by lidar timestamp and stores, per frame, an (N,9)
array `[x,y,z,l,w,h,yaw,class,score]` in the lidar frame (standard CCW heading,
the OpenPCDet/MS3D convention that `lidar_gt.Boxes` stores natively). The class
column is +/-1: magnitude 1 = Vehicle, and the SIGN is the MS3D ignore flag
(negative = low-confidence pseudo-label, excluded from the training loss).

For a radar frame at time t_r we take the nearest GT (lidar) frame t_l and map its
boxes lidar->radar with a single SE3 built from world poses:

    T_radar<-lidar = inv(T_world_radar(t_r)) @ T_world_lidar(t_l)

which captures both the static radar/lidar extrinsic and the ego motion across
the small t_r - t_l gap. Object motion within that gap (<=~0.05 s) is ignored.
"""
from __future__ import annotations
import pickle
import numpy as np

from lidar_gt.boxes import Boxes
from lidar_gt.util.transforms import transform_points, rot_z
from .radar import RadarClip


def _boxes_to_frame(boxes: Boxes, T: np.ndarray) -> Boxes:
    """Transform Boxes by 4x4 T, mapping the heading as a direction vector through R.

    Boxes.transform updates yaw additively, which is only correct for a pure yaw
    rotation. The radar<-lidar extrinsic includes a z-flip (its xy 2x2 block is a
    reflection), so the heading must be reflected, not offset. Rotating the unit
    heading vector through R handles rotation and reflection/z-flip uniformly.
    """
    rotation = np.asarray(T)[:3, :3]
    out_boxes = boxes.boxes.copy()
    out_boxes[:, :3] = transform_points(T, boxes.boxes[:, :3])
    dir_x, dir_y = np.cos(boxes.boxes[:, 6]), np.sin(boxes.boxes[:, 6])
    new_dir_x = rotation[0, 0] * dir_x + rotation[0, 1] * dir_y
    new_dir_y = rotation[1, 0] * dir_x + rotation[1, 1] * dir_y
    out_boxes[:, 6] = np.arctan2(new_dir_y, new_dir_x)
    return Boxes(out_boxes, boxes.scores, boxes.labels, boxes.track_ids, boxes.velocities)


class RadarLabeler:
    def __init__(self, ps_dict_path: str, clip: RadarClip, max_dt_us: int = 60_000,
                 rotate_deg: float = 0.0):
        with open(ps_dict_path, "rb") as fh:
            self._ps = pickle.load(fh)
        self.clip = clip
        self.max_dt_us = int(max_dt_us)
        # final_ps from the vehicle-aligned lidar pipeline is stored rotated +deg;
        # undo it to the lidar frame before the world-pose lidar->radar mapping.
        self.rotate_deg = float(rotate_deg)
        self._gt_ts = np.array(sorted(int(k) for k in self._ps), dtype=np.int64)
        # lidar pose lookup: timestamp -> T_world_lidar, from the same pyboreas seq
        self._lidar = clip.seq.lidar_frames
        self._lidar_ts = np.array([int(f.timestamp_micro) for f in self._lidar], dtype=np.int64)

    # ---- helpers ------------------------------------------------------------
    @staticmethod
    def _nearest(ts_sorted: np.ndarray, target: int):
        insert = int(np.searchsorted(ts_sorted, target))
        candidates = [idx for idx in (insert - 1, insert) if 0 <= idx < len(ts_sorted)]
        nearest = min(candidates, key=lambda idx: abs(int(ts_sorted[idx]) - target))
        return int(ts_sorted[nearest]), abs(int(ts_sorted[nearest]) - target)

    def _gt_boxes_lidar(self, lidar_ts: int):
        entry = self._ps[str(lidar_ts)]
        gt_array = np.asarray(entry["gt_boxes"], dtype=np.float64).reshape(-1, 9)
        vel = entry.get("global_velocity")        # world-frame [vx, vy] m/s (MCTrack labels), else None
        vel = None if vel is None else np.asarray(vel, dtype=np.float64).reshape(-1, 2)
        # MCTrack track ids: needed to associate the same object across frames, which is how the
        # multi-frame flow supervision (RaFD) is built. Absent for non-MCTrack labels -> Boxes fills -1.
        tid = entry.get("track_ids")
        tid = None if tid is None else np.asarray(tid, dtype=np.int64).reshape(-1)
        boxes = Boxes(gt_array[:, :7], scores=gt_array[:, 8],
                      labels=["Vehicle"] * len(gt_array), track_ids=tid, velocities=vel)
        if self.rotate_deg:                       # rotated final_ps -> lidar frame (velocity is world-frame: untouched)
            boxes = boxes.transform(rot_z(-self.rotate_deg))
        ignore = gt_array[:, 7] < 0  # MS3D sign convention
        return boxes, ignore

    def _T_world_lidar(self, lidar_ts: int) -> np.ndarray:
        nearest_ts, _ = self._nearest(self._lidar_ts, lidar_ts)
        idx = int(np.where(self._lidar_ts == nearest_ts)[0][0])
        return np.asarray(self._lidar[idx].pose, dtype=np.float64)

    # ---- main API -----------------------------------------------------------
    def has_gt_for(self, radar_frame_id: str) -> bool:
        """True if a GT (lidar) frame falls within max_dt_us of this radar frame."""
        _, dt = self._nearest(self._gt_ts, int(radar_frame_id))
        return dt <= self.max_dt_us

    def boxes_for_radar(self, radar_frame_id: str):
        """Radar-frame Boxes (cropped to the BEV) + bool ignore mask. Empty if no
        GT frame falls within max_dt_us of this radar frame."""
        radar_ts = int(radar_frame_id)
        lidar_ts, dt = self._nearest(self._gt_ts, radar_ts)
        if dt > self.max_dt_us:
            return Boxes.empty(), np.zeros(0, dtype=bool)

        boxes, ignore = self._gt_boxes_lidar(lidar_ts)
        if len(boxes) == 0:
            return boxes, ignore

        T_radar_lidar = np.linalg.inv(self.clip.pose(radar_frame_id)) @ self._T_world_lidar(lidar_ts)
        boxes = _boxes_to_frame(boxes, T_radar_lidar)
        if boxes.velocities is not None:          # world-frame velocity -> radar frame (rotation only)
            R_radar_world = self.clip.pose(radar_frame_id)[:3, :3].T
            boxes.velocities = boxes.velocities @ R_radar_world[:2, :2].T

        range_m = self.clip.grid.range_m
        x, y = boxes.boxes[:, 0], boxes.boxes[:, 1]
        keep = (np.abs(x) <= range_m) & (np.abs(y) <= range_m)
        return boxes[keep], ignore[keep]
