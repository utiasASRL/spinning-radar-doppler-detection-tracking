"""Iterate a Boreas sequence: pair each lidar .bin with the nearest camera .png.

Boreas filename format: "<microseconds>.bin" / ".png". We sync by nearest µs
timestamp (typically the lidar arrives at ~10 Hz and camera at ~10 Hz with a
small phase offset).

Point cloud is 6-feat (x,y,z,intensity,ring,time). The detector adapter slices
to whatever the model wants — this layer just exposes the path + metadata.

Multi-sweep accumulation: nuScenes-trained models (CenterPoint, BEVFusion)
expect 10 motion-compensated sweeps stacked into one (N, 5) tensor with a
per-point time-delta channel. `accumulated_sweeps()` reads applanix/lidar_poses.csv
to ego-motion-compensate prior sweeps into the current frame.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np

from lidar_gt.calib.boreas import BoreasCalib
from .base import FrameSample


def _euler_zyx_to_R(roll: float, pitch: float, heading: float) -> np.ndarray:
    """Applanix gives heading in NED convention (CW from north). Our world
    frame is ENU (X=east, Y=north, Z=up). Convert: yaw_ENU = pi/2 - heading.
    Pitch and roll signs also flip when going NED -> ENU (negate Y and Z axes).
    Returns R such that p_world_ENU = R @ p_body."""
    yaw = np.pi / 2 - heading
    cr, sr = np.cos(roll), np.sin(-roll)        # roll about body-x; flip sign for ENU
    cp, sp = np.cos(pitch), np.sin(-pitch)      # pitch about body-y; flip sign for ENU
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


class BoreasSequence:
    def __init__(self, seq_root: str | Path):
        self.root = Path(seq_root)
        self.lidar_dir = self.root / "lidar"
        self.camera_dir = self.root / "camera"
        self.calib = BoreasCalib.from_calib_dir(self.root / "calib")
        self._lidar_ts: List[int] = sorted(int(p.stem) for p in self.lidar_dir.glob("*.bin"))
        self._cam_ts: List[int] = sorted(int(p.stem) for p in self.camera_dir.glob("*.png")) \
            if self.camera_dir.is_dir() else []
        self._cam_ts_arr = np.array(self._cam_ts, dtype=np.int64) if self._cam_ts else None
        self._poses: Dict[int, np.ndarray] = self._load_lidar_poses()

    def _load_lidar_poses(self) -> Dict[int, np.ndarray]:
        """Parse applanix/lidar_poses.csv into {ts_us: 4x4 T_world_lidar}.

        Accepts either GPSTime (working slice) or ROSTime (boreas-objects-v1)
        as the timestamp column.
        """
        csv_path = self.root / "applanix" / "lidar_poses.csv"
        if not csv_path.is_file():
            return {}
        poses: Dict[int, np.ndarray] = {}
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            ts_col = next((c for c in ("GPSTime", "ROSTime", "timestamp")
                           if c in fieldnames), None)
            if ts_col is None:
                return {}
            for row in reader:
                ts = int(row[ts_col])
                e = float(row["easting"]); n = float(row["northing"]); a = float(row["altitude"])
                roll = float(row["roll"]); pitch = float(row["pitch"]); heading = float(row["heading"])
                R = _euler_zyx_to_R(roll, pitch, heading)
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = R
                T[:3, 3] = [e, n, a]
                poses[ts] = T
        return poses

    def has_poses(self) -> bool:
        return len(self._poses) > 0

    def get_pose(self, ts: int) -> Optional[np.ndarray]:
        return self._poses.get(ts)

    def __len__(self) -> int:
        return len(self._lidar_ts)

    def _nearest_camera(self, lidar_ts: int) -> Optional[int]:
        if self._cam_ts_arr is None or len(self._cam_ts_arr) == 0:
            return None
        idx = int(np.argmin(np.abs(self._cam_ts_arr - lidar_ts)))
        return int(self._cam_ts_arr[idx])

    def get(self, i: int) -> FrameSample:
        lidar_ts = self._lidar_ts[i]
        lidar_path = self.lidar_dir / f"{lidar_ts}.bin"
        cam_ts = self._nearest_camera(lidar_ts)
        image_path = (self.camera_dir / f"{cam_ts}.png") if cam_ts is not None else None
        lidar2img = self.calib.lidar2img if image_path is not None else None
        return FrameSample(
            frame_id=str(lidar_ts),
            lidar_path=lidar_path,
            image_path=image_path,
            lidar2img=lidar2img,
            timestamp_us=lidar_ts,
        )

    def __iter__(self) -> Iterator[FrameSample]:
        for i in range(len(self)):
            yield self.get(i)

    def slice(self, start: int = 0, stop: Optional[int] = None, step: int = 1) -> Iterator[FrameSample]:
        stop = len(self) if stop is None else stop
        for i in range(start, stop, step):
            yield self.get(i)

    def accumulated_sweeps(
        self,
        frame_index: int,
        num_sweeps: int,
        target_dim: int = 5,
        pcd_range: Optional[tuple] = None,
        max_points: Optional[int] = None,
    ) -> np.ndarray:
        """Stack `num_sweeps` lidar frames (current + prior) motion-compensated
        into the current frame's coordinate system.

        Returns (N_total, target_dim). target_dim semantics:
          - 4: (x, y, z, intensity_norm) — drops time_delta; for KITTI-style models
          - 5: (x, y, z, intensity_norm, time_delta_seconds) — nuScenes convention,
               time_delta = 0 for current sweep, negative for prior sweeps.

        Falls back to single-sweep if poses unavailable or num_sweeps<=1.
        """
        cur_ts = self._lidar_ts[frame_index]
        if num_sweeps <= 1 or not self.has_poses():
            return load_boreas_points(self.lidar_dir / f"{cur_ts}.bin", use_dim=target_dim)

        T_world_cur = self.get_pose(cur_ts)
        if T_world_cur is None:
            return load_boreas_points(self.lidar_dir / f"{cur_ts}.bin", use_dim=target_dim)
        T_cur_world = np.linalg.inv(T_world_cur)

        sweeps: List[np.ndarray] = []
        for j in range(num_sweeps):
            idx = frame_index - j
            if idx < 0:
                break
            ts = self._lidar_ts[idx]
            T_world_prior = self.get_pose(ts)
            if T_world_prior is None:
                continue
            pts = np.fromfile(str(self.lidar_dir / f"{ts}.bin"), dtype=np.float32).reshape(-1, 6)
            xyz = pts[:, :3].astype(np.float64)
            intensity = (pts[:, 3:4] / 255.0).astype(np.float32)

            if j == 0:
                xyz_cur = xyz
            else:
                T_cur_prior = T_cur_world @ T_world_prior
                R = T_cur_prior[:3, :3]
                t = T_cur_prior[:3, 3]
                xyz_cur = xyz @ R.T + t

            xyz_cur = xyz_cur.astype(np.float32)
            # Range filter (drops points the model's voxelizer would reject anyway)
            if pcd_range is not None:
                x0, y0, z0, x1, y1, z1 = pcd_range
                m = ((xyz_cur[:, 0] >= x0) & (xyz_cur[:, 0] <= x1)
                     & (xyz_cur[:, 1] >= y0) & (xyz_cur[:, 1] <= y1)
                     & (xyz_cur[:, 2] >= z0) & (xyz_cur[:, 2] <= z1))
                xyz_cur = xyz_cur[m]
                intensity = intensity[m]
                if not m.any():
                    continue
            n = xyz_cur.shape[0]
            zero = np.zeros((n, 1), dtype=np.float32)
            if target_dim == 3:
                sweeps.append(xyz_cur)
            elif target_dim == 4:
                sweeps.append(np.concatenate([xyz_cur, intensity], axis=1))
            elif target_dim == 5:
                dt = np.full((n, 1), (ts - cur_ts) * 1e-6, dtype=np.float32)
                sweeps.append(np.concatenate([xyz_cur, intensity, dt], axis=1))
            elif target_dim == 6:
                # Waymo: (xyz, intensity, elongation=0, NLZ=0); we treat the
                # last channel as time_delta-equivalent for multi-sweep input.
                dt = np.full((n, 1), (ts - cur_ts) * 1e-6, dtype=np.float32)
                sweeps.append(np.concatenate([xyz_cur, intensity, zero, dt], axis=1))
            else:
                raise ValueError(f"unsupported target_dim={target_dim} for multi-sweep")
        if not sweeps:
            return load_boreas_points(self.lidar_dir / f"{cur_ts}.bin", use_dim=target_dim)
        out = np.concatenate(sweeps, axis=0)
        # Subsample to match the training-time point density. Boreas 128-beam
        # is ~5x denser than nuScenes 32-beam; feeding more points than the
        # voxelizer's max_voxels cap is wasted compute (and also OOD).
        if max_points is not None and out.shape[0] > max_points:
            rng = np.random.default_rng(seed=cur_ts)  # deterministic per-frame
            idx = rng.choice(out.shape[0], size=max_points, replace=False)
            out = out[idx]
        return out


def load_boreas_points(bin_path: str | Path, use_dim: int = 4) -> np.ndarray:
    """Load 6-feat .bin and return (N, use_dim) with intensity scaled to [0, 1].

    use_dim:
      3 -> (x, y, z)
      4 -> (x, y, z, intensity)              KITTI
      5 -> (x, y, z, intensity, 0)           nuScenes (zero-pad sweep-time)
      6 -> (x, y, z, intensity, 0, 0)        Waymo (zero-pad elongation, NLZ_flag)
    """
    pts = np.fromfile(str(bin_path), dtype=np.float32).reshape(-1, 6)
    xyz = pts[:, :3]
    intensity = (pts[:, 3:4] / 255.0).astype(np.float32)
    n = pts.shape[0]
    if use_dim == 3:
        return xyz
    if use_dim == 4:
        return np.concatenate([xyz, intensity], axis=1)
    zero = np.zeros((n, 1), dtype=np.float32)
    if use_dim == 5:
        return np.concatenate([xyz, intensity, zero], axis=1)
    if use_dim == 6:
        return np.concatenate([xyz, intensity, zero, zero], axis=1)
    raise ValueError(f"unsupported use_dim={use_dim}")
