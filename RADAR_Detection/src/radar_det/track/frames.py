"""Radar-frame boxes <-> world, using the same timing model the ground truth was built with.

This is the only module that knows the radar<-lidar extrinsic, deliberately, so the
round-trip test has a single target.

Two things here are easy to get wrong and are the reason this is not a one-liner:

1. `Boxes.transform()` CANNOT be used. It adds a scalar `dyaw = -rot_to_yaw(T[:3,:3])`
   to every heading, which is only valid when T is a pure z-rotation. The lidar->radar
   extrinsic contains a z-flip (its 2x2 in-plane block has det = -1, the full 3x3 is a
   proper rotation about a horizontal axis), so the composed world<-radar rotation is
   NOT a pure z-rotation. `lidar_gt.transfer.transfer_frame` avoids `Boxes.transform`
   for exactly this reason and extracts heading from the composed matrix; we mirror it.
   Headings are therefore carried as DIRECTIONS through the full 3x3, never as angles
   plus an offset.

2. A radar scan is not an instant. It sweeps ~250 ms, and the GT placed each box at the
   time its own azimuth was swept, not at the frame timestamp. At 60 km/h the ego moves
   ~4 m per scan, so using one pose per frame would misplace boxes by up to ~2 m in a
   way that varies with bearing. We reuse `AzimuthClock` + `PoseInterp` from the
   transfer stage so predictions land in world on the same clock as the labels.

Yaw convention: `Boxes` carries standard CCW heading. The transfer CSV stores the
negated (boreas phi_ol) convention and `CsvRadarLabeler` negates on read, so detector
output is already standard CCW in the radar frame -- no extra flip here.
"""
from __future__ import annotations

import numpy as np

from lidar_gt.boxes import Boxes
from lidar_gt.transfer import AzimuthClock, PoseInterp

_TS_MAX = 2 ** 63 - 1


class RadarWorld:
    """Per-sequence radar<->world mapping on the scan-accurate clock."""

    def __init__(self, root: str, seq: str):
        from pyboreas import BoreasDataset
        from ct_track.loaders.mctrack import load_sensor_poses   # same source transfer.py uses

        boreas = BoreasDataset(root, split=[[seq, 0, _TS_MAX]], verbose=False)
        s = boreas.sequences[0]
        if not s.radar_frames:
            raise FileNotFoundError(f"{seq}: no radar frames under {root}")
        self.seq = seq
        self._frames = {str(int(f.timestamp_micro)): f for f in s.radar_frames}
        T_lidar_radar = np.linalg.inv(np.asarray(s.calib.T_radar_lidar, dtype=float))
        poses_csv = f"{root}/{seq}/applanix/lidar_poses.csv"
        self.pose = PoseInterp(load_sensor_poses(poses_csv), T_lidar_radar)
        self._clocks: dict = {}

    def frame_ids(self):
        return sorted(self._frames, key=int)

    def clock(self, frame_id: str) -> AzimuthClock:
        """Azimuth->time map for one scan. Cached: decoding the scan is the dominant
        cost here and tracking touches each frame more than once."""
        fid = str(frame_id)
        if fid not in self._clocks:
            f = self._frames[fid]
            f.load_data()
            self._clocks[fid] = AzimuthClock(f.azimuths, f.timestamps)
            f.unload_data()
        return self._clocks[fid]

    # ---- radar -> world ------------------------------------------------------
    def to_world(self, frame_id: str, boxes: Boxes):
        """(world Boxes, per-box sweep time). Empty in -> empty out."""
        if len(boxes) == 0:
            return Boxes.empty(), np.zeros(0)
        clock = self.clock(frame_id)
        out = boxes.boxes.copy()
        times = np.zeros(len(boxes))
        vel = None if boxes.velocities is None else boxes.velocities.copy()
        for i, b in enumerate(boxes.boxes):
            x, y, z, yaw = b[0], b[1], b[2], b[6]
            t = clock.t(float(np.arctan2(y, x) % (2.0 * np.pi)))
            T = self.pose(t)
            out[i, :3] = (T @ np.array([x, y, z, 1.0]))[:3]
            d = T[:3, :3] @ np.array([np.cos(yaw), np.sin(yaw), 0.0])
            out[i, 6] = np.arctan2(d[1], d[0])
            times[i] = t
            if vel is not None:
                # velocity is a free vector: rotate, never translate
                vw = T[:3, :3] @ np.array([vel[i, 0], vel[i, 1], 0.0])
                vel[i] = vw[:2]
        return Boxes(out, boxes.scores, boxes.labels, boxes.track_ids, vel), times

    # ---- world -> radar ------------------------------------------------------
    def to_radar(self, boxes_world: Boxes, times: np.ndarray) -> Boxes:
        """Inverse of `to_world`, at the same per-box times. Needed to bring tracked
        boxes back into the frame the labels and the video renderer live in."""
        if len(boxes_world) == 0:
            return Boxes.empty()
        out = boxes_world.boxes.copy()
        for i, b in enumerate(boxes_world.boxes):
            T = np.linalg.inv(self.pose(float(times[i])))
            out[i, :3] = (T @ np.array([b[0], b[1], b[2], 1.0]))[:3]
            d = T[:3, :3] @ np.array([np.cos(b[6]), np.sin(b[6]), 0.0])
            out[i, 6] = np.arctan2(d[1], d[0])
        return Boxes(out, boxes_world.scores, boxes_world.labels,
                     boxes_world.track_ids, boxes_world.velocities)
