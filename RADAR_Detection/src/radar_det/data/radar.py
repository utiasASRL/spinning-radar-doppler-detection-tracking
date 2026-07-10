"""RadarClip — one radar sequence as frame-id-keyed BEV images + poses.

Wraps pyboreas so the rest of radar_det never touches BoreasDataset plumbing.
Each radar frame is rendered to the Cartesian BEV image defined by a `BevGrid`
(via pyboreas `polar_to_cart`), so image pixels and `BevGrid`'s metric<->pixel
mapping share one convention. Also exposes the radar pose (T_world_radar) and the
static extrinsic (T_radar_lidar) needed to bring lidar-frame GT into radar frames.
"""
from __future__ import annotations
from typing import List
import numpy as np

from pyboreas import BoreasDataset
from .bev import BevGrid
from ..util.doppler import (pair0, pair_velocity_validity, doppler_bev, midpoint_azimuths,
                            remove_ego, VELOCITY_SCALE)

_TS_MAX = 9_999_999_999_999_999


class RadarClip:
    def __init__(self, root: str, seq_id: str, grid: BevGrid, doppler_csv: str = None,
                 doppler_mode: str = "vel_val", doppler_ego_remove: bool = False):
        dataset = BoreasDataset(root, split=[[seq_id, 0, _TS_MAX]], verbose=False)
        self.seq = dataset.sequences[0]
        self.grid = grid
        self._radar = self.seq.radar_frames
        self._by_id = {str(int(frame.timestamp_micro)): frame for frame in self._radar}
        self.T_radar_lidar = np.asarray(self.seq.calib.T_radar_lidar, dtype=np.float64)
        self.doppler = self._load_doppler(doppler_csv) if doppler_csv else None
        # doppler_mode: "vel_val" -> [power,vel,validity]; "vel"/"val" -> [power,vel|validity]
        self.doppler_mode = doppler_mode
        self.doppler_ego_remove = doppler_ego_remove  # subtract GT-pose ego from the velocity channel
        self._ego = None                              # lazy (ts, pos, idx) cache for ego_velocity

    # ---- frames -------------------------------------------------------------
    def frame_ids(self) -> List[str]:
        return [str(int(frame.timestamp_micro)) for frame in self._radar]

    def timestamps(self) -> np.ndarray:
        """Radar frame timestamps (micros), sorted ascending."""
        return np.array([int(frame.timestamp_micro) for frame in self._radar], dtype=np.int64)

    def __len__(self) -> int:
        return len(self._radar)

    def _frame(self, frame_id: str):
        return self._by_id[str(frame_id)]

    # ---- per-frame accessors ------------------------------------------------
    @property
    def num_channels(self) -> int:
        if self.doppler is None:
            return 1
        return 3 if self.doppler_mode == "vel_val" else 2

    def ego_velocity(self, frame_id: str):
        """Radar-frame ego velocity (vx, vy) from the GT poses: central finite-difference
        of the world radar position across neighbouring frames, rotated world->radar.
        (0, 0) at clip ends. Used to ego-compensate the doppler velocity channel."""
        if self._ego is None:                          # lazy build: sorted ts + world positions
            ts = self.timestamps()
            pos = {int(t): self.pose(str(int(t)))[:2, 3] for t in ts}
            self._ego = (ts, pos, {int(t): i for i, t in enumerate(ts)})
        ts, pos, idx = self._ego
        i = idx[int(frame_id)]
        if i == 0 or i == len(ts) - 1:
            return 0.0, 0.0
        t_prev, t_next = int(ts[i - 1]), int(ts[i + 1])
        v_world = (pos[t_next] - pos[t_prev]) / ((t_next - t_prev) / 1e6)
        v_radar = self.pose(str(int(frame_id)))[:2, :2].T @ v_world   # world->radar rotation
        return float(v_radar[0]), float(v_radar[1])

    def _cart_power(self, frame) -> np.ndarray:
        cartesian = frame.polar_to_cart(self.grid.resolution, self.grid.size, in_place=False)
        cartesian = np.asarray(cartesian, dtype=np.float32)
        peak = float(cartesian.max())
        if peak > 1.0:  # pyboreas may hand back uint8-scaled power
            cartesian /= 255.0 if peak > 1.5 else peak
        return cartesian

    def bev_image(self, frame_id: str) -> np.ndarray:
        """(size, size) float32 BEV power image in [0, 1], ego at centre."""
        frame = self._frame(frame_id)
        frame.load_data()
        power = self._cart_power(frame)
        frame.polar = None  # free the polar buffer
        return power

    def image(self, frame_id: str) -> np.ndarray:
        """(C, size, size) float32 model input. C=1 (power); with a doppler CSV, C=2 or 3
        per doppler_mode: "vel_val"->[power,vel,validity], "vel"->[power,vel],
        "val"->[power,validity]. Velocity is normalised to ~[-1,1] (m/s / VELOCITY_SCALE)
        and, when doppler_ego_remove is set, is the GT-ego-removed residual (util.doppler);
        validity is [0,1]; all warped onto the power BEV grid."""
        frame = self._frame(frame_id)
        frame.load_data()
        power = self._cart_power(frame)
        if self.doppler is None:
            frame.polar = None
            return power[None]
        pairs = self.doppler.get(str(frame_id))
        if pairs is None:  # radar frame with no doppler rows -> both channels invalid
            velocity, validity = np.zeros_like(power), np.zeros_like(power)
        else:
            vel_vec, val_vec = pairs
            if self.doppler_ego_remove:  # subtract the GT-pose ego projection per azimuth
                mid = midpoint_azimuths(frame.azimuths)
                vel_vec = remove_ego(mid, vel_vec, val_vec, *self.ego_velocity(frame_id))
            velocity, validity = doppler_bev(frame.azimuths, frame.resolution, vel_vec, val_vec,
                                             self.grid.resolution, self.grid.size)
            velocity = np.clip(velocity / VELOCITY_SCALE, -1.0, 1.0)
        frame.polar = None
        if self.doppler_mode == "vel":
            return np.stack([power, velocity.astype(np.float32)])
        if self.doppler_mode == "val":
            return np.stack([power, validity.astype(np.float32)])
        return np.stack([power, velocity.astype(np.float32), validity.astype(np.float32)])

    def _load_doppler(self, csv_path: str) -> dict:
        """CSV -> {frame_id: (velocity[M], validity[M])} pair vectors, each frame's wrap
        pair (M-1) stitched from the next frame in time (see util.doppler)."""
        import pandas as pd
        df = pd.read_csv(csv_path, usecols=["frame_timestamp", "dopp_velocity", "azimuth_idx"])
        groups = {int(ts): (g["azimuth_idx"].to_numpy(), g["dopp_velocity"].to_numpy())
                  for ts, g in df.groupby("frame_timestamp")}
        order = sorted(groups)
        num_azimuths = int(df["azimuth_idx"].max()) + 2   # 399 pairs -> 400 azimuths
        out = {}
        for i, ts in enumerate(order):
            idx, vel = groups[ts]
            nxt = groups[order[i + 1]] if i + 1 < len(order) else None
            next_pair0 = pair0(*nxt) if nxt is not None else None
            out[str(ts)] = pair_velocity_validity(idx, vel, num_azimuths, next_pair0)
        return out

    def pose(self, frame_id: str) -> np.ndarray:
        """4x4 T_world_radar for this frame."""
        return np.asarray(self._frame(frame_id).pose, dtype=np.float64)
