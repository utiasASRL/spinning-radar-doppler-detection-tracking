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

from pathlib import Path

from pyboreas import BoreasDataset
from pyboreas.data.calib import Calib
from pyboreas.data.sensors import Radar as _RadarFrame
from .bev import BevGrid
from ..util.doppler import (pair0, pair_velocity_validity, midpoint_azimuths, render_per_azimuth,
                            remove_ego, filter_validity_runs, remove_doppler_shift,
                            sample_sensor_velocity, fit_ego_velocity, interp_ego_knots,
                            VELOCITY_SCALE)

_TS_MAX = 9_999_999_999_999_999

# ego-velocity sidecar CSV (cluster/export_velocity.py): one row per radar frame,
# the applanix knots RadarClip._velocity_knots reads locally — world (ENU) velocity
# and R_world_radar (row-major), so pose-free stagings can run remove_doppler.
VELOCITY_CSV_HEADER = ["frame", "vx", "vy", "vz",
                       "r00", "r01", "r02", "r10", "r11", "r12", "r20", "r21", "r22"]


def _load_ego_rows(csv_path: str) -> dict:
    """doppler_velocities.csv -> {frame_id: (azimuths (K,), velocities (K,))} raw rows,
    the input of the per-scan ego fit (`fit_ego_velocity`). NaN velocities dropped."""
    import pandas as pd
    df = pd.read_csv(csv_path, usecols=["frame_timestamp", "dopp_azimuth", "dopp_velocity"])
    df = df.dropna(subset=["dopp_velocity"])
    return {str(int(ts)): (g["dopp_azimuth"].to_numpy(np.float64),
                           g["dopp_velocity"].to_numpy(np.float64))
            for ts, g in df.groupby("frame_timestamp")}


def _load_velocity_knots(csv_path: str):
    """velocity sidecar CSV -> (ts (K,), v_world (K,3), R_world_radar (K,3,3)), ts-sorted."""
    with open(csv_path) as fh:
        header = fh.readline().strip().split(",")
        if header != VELOCITY_CSV_HEADER:
            raise ValueError(f"{csv_path}: unexpected header {header}")
        rows = np.loadtxt(fh, delimiter=",", dtype=np.float64, ndmin=2)
    order = np.argsort(rows[:, 0])
    rows = rows[order]
    ts = rows[:, 0].astype(np.int64)
    return ts, rows[:, 1:4], rows[:, 4:13].reshape(-1, 3, 3)


class RadarClip:
    def __init__(self, root: str, seq_id: str, grid: BevGrid, doppler_csv: str = None,
                 doppler_mode: str = "vel_val", doppler_ego_remove: bool = False,
                 remove_offset: bool = True, doppler_neighbors: int = 0,
                 remove_doppler: bool = False, remove_doppler_velocity: str = "gt"):
        if remove_doppler and remove_doppler_velocity not in ("gt", "doppler"):
            raise ValueError(f"remove_doppler_velocity must be 'gt' or 'doppler', "
                             f"got {remove_doppler_velocity!r}")
        dataset = BoreasDataset(root, split=[[seq_id, 0, _TS_MAX]], verbose=False)
        self.seq = dataset.sequences[0]
        self.grid = grid
        self._radar = self.seq.radar_frames
        self._by_id = {str(int(frame.timestamp_micro)): frame for frame in self._radar}
        self.T_radar_lidar = np.asarray(self.seq.calib.T_radar_lidar, dtype=np.float64)
        self.remove_offset = remove_offset  # correct the radar intrinsic range offset on the polar scan
        self._radar_offset = self.seq.calib.radar_offset
        # ego-motion Doppler range correction on the polar scan. Velocity source:
        # "gt" = applanix knots; "doppler" = per-scan fits of the scan's own doppler
        # measurements (fit_ego_velocity; GT-grade: median err 0.14 m/s), no applanix.
        self.remove_doppler = remove_doppler
        self.remove_doppler_velocity = remove_doppler_velocity
        self._doppler_beta = float(self.seq.calib.radar_doppler_beta) if remove_doppler else 0.0
        self._vel_knots = None              # lazy (ts, v_world, R_world_radar) applanix knots
        self._ego_rows = (_load_ego_rows(str(Path(root) / seq_id / "media" / "doppler_velocities.csv"))
                          if remove_doppler and remove_doppler_velocity == "doppler" else None)
        self._est_cache = {}                # frame_id -> per-scan ego fit (2,) or None
        self._fid_pos = None                # lazy frame_id -> index into self._radar
        self.doppler = self._load_doppler(doppler_csv) if doppler_csv else None
        # doppler_mode: "vel_val" -> [power,vel,validity]; "vel"/"val" -> [power,vel|validity]
        self.doppler_mode = doppler_mode
        self.doppler_ego_remove = doppler_ego_remove  # subtract GT-pose ego from the velocity channel
        self.doppler_neighbors = int(doppler_neighbors)  # contiguous-NaN validity filter X (0 = raw)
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

    def _velocity_knots(self):
        """Lazy applanix GT knots for per-azimuth ego velocity sampling: sorted frame
        timestamps (micros), world (ENU) velocities (K,3), R_world_radar (K,3,3)."""
        if self._vel_knots is None:
            ts = np.array([int(f.timestamp_micro) for f in self._radar], dtype=np.int64)
            v_world = np.stack([np.asarray(f.velocity, dtype=np.float64).ravel()[:3]
                                for f in self._radar])
            rot = np.stack([np.asarray(f.pose, dtype=np.float64)[:3, :3] for f in self._radar])
            self._vel_knots = (ts, v_world, rot)
        return self._vel_knots

    def _est_knot(self, frame_id: str):
        """Per-scan doppler-fit ego velocity (2,) — cached; None when the scan has too
        few doppler measurements to fit (< 10 rows)."""
        if frame_id not in self._est_cache:
            rows = self._ego_rows.get(str(frame_id))
            self._est_cache[frame_id] = (fit_ego_velocity(*rows)
                                         if rows is not None and len(rows[0]) >= 10 else None)
        return self._est_cache[frame_id]

    def _est_velocity(self, frame) -> np.ndarray:
        """(M, 2) per-azimuth ego velocity from the neighbouring scans' doppler fits,
        lerped at each azimuth timestamp — the GT knot interpolation, sans applanix.
        Zero (no correction) in the rare case no neighbouring scan has a fit."""
        if self._fid_pos is None:
            self._fid_pos = {str(int(f.timestamp_micro)): i for i, f in enumerate(self._radar)}
        i = self._fid_pos[str(int(frame.timestamp_micro))]
        knots = [(int(f.timestamp_micro), self._est_knot(str(int(f.timestamp_micro))))
                 for f in self._radar[max(0, i - 1): i + 2]]
        knots = [(t, v) for t, v in knots if v is not None]
        times = np.asarray(frame.timestamps, dtype=np.int64).ravel()
        if not knots:
            return np.zeros((len(times), 2))
        return interp_ego_knots(times, np.array([t for t, _ in knots], dtype=np.float64),
                                np.stack([v for _, v in knots]))

    def _cart_power(self, frame) -> np.ndarray:
        if self.remove_offset:  # constant per-azimuth range shift on the polar scan (calib intrinsic)
            frame.remove_offset(self._radar_offset)
            np.clip(frame.polar, 0.0, 1.0, out=frame.polar)  # cubic warp can overshoot [0,1]; power must stay in range
        if self.remove_doppler:  # ego-motion Doppler range shift, per-azimuth velocity
            if frame.chirp_type is None:
                raise RuntimeError("remove_doppler needs Boreas-RT scans (chirp_type)")
            if self.remove_doppler_velocity == "doppler":  # scan-fit knots, no applanix
                vel = self._est_velocity(frame)
            else:
                vel = sample_sensor_velocity(frame.timestamps, *self._velocity_knots())
            frame.polar = remove_doppler_shift(frame.polar, frame.azimuths, frame.chirp_type,
                                               frame.resolution, self._doppler_beta, vel)
            np.clip(frame.polar, 0.0, 1.0, out=frame.polar)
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
        need_vel = self.doppler_mode != "val"   # each BEV warp is costly; render only used channels
        need_val = self.doppler_mode != "vel"
        velocity = validity = None
        if pairs is None:  # radar frame with no doppler rows -> both channels invalid
            velocity, validity = np.zeros_like(power), np.zeros_like(power)
        else:
            vel_vec, val_vec = pairs
            if self.doppler_neighbors:   # keep only invalid runs long enough to be movers
                val_vec = filter_validity_runs(val_vec, self.doppler_neighbors)
            if self.doppler_ego_remove:  # subtract the GT-pose ego projection per azimuth
                mid = midpoint_azimuths(frame.azimuths)
                vel_vec = remove_ego(mid, vel_vec, val_vec, *self.ego_velocity(frame_id))
            mid_az = midpoint_azimuths(frame.azimuths)
            if need_vel:
                velocity = render_per_azimuth(mid_az, vel_vec, frame.resolution,
                                              self.grid.resolution, self.grid.size)
                velocity = np.clip(velocity / VELOCITY_SCALE, -1.0, 1.0)
            if need_val:
                validity = render_per_azimuth(mid_az, val_vec, frame.resolution,
                                              self.grid.resolution, self.grid.size)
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


class PngRadarClip(RadarClip):
    """Poses-free RadarClip over `{root}/{seq}/radar/*.png` + `{root}/{seq}/calib/`
    only (no applanix, no pyboreas Sequence). For training against pre-projected
    radar-frame label CSVs (transfer stage), where nothing needs poses; `pose()`,
    `ego_velocity()` and hence doppler_ego_remove are unavailable — plain doppler
    channels (velocity/validity from the CSV) work. `remove_doppler` works when a
    `velocity_csv` sidecar is given: the per-frame ego-velocity knots a full
    RadarClip would read from applanix (cluster/export_velocity.py writes them)."""

    def __init__(self, root: str, seq_id: str, grid: BevGrid, remove_offset: bool = True,
                 doppler_csv: str = None, doppler_mode: str = "vel_val",
                 doppler_neighbors: int = 0, remove_doppler: bool = False,
                 velocity_csv: str = None, remove_doppler_velocity: str = "gt"):
        if remove_doppler and remove_doppler_velocity not in ("gt", "doppler"):
            raise ValueError(f"remove_doppler_velocity must be 'gt' or 'doppler', "
                             f"got {remove_doppler_velocity!r}")
        if remove_doppler and remove_doppler_velocity == "gt" and not velocity_csv:
            raise ValueError("remove_doppler with velocity 'gt' on PngRadarClip needs a "
                             "velocity_csv sidecar (cluster/export_velocity.py) — png-only "
                             "stagings have no applanix; or use remove_doppler_velocity: doppler")
        pngs = sorted((Path(root) / seq_id / "radar").glob("*.png"))
        if not pngs:
            raise FileNotFoundError(f"no radar pngs under {Path(root) / seq_id / 'radar'}")
        calib = Calib(str(Path(root) / seq_id / "calib"))
        self.seq = None
        self.grid = grid
        self._radar = [_RadarFrame(str(p)) for p in pngs]
        self._by_id = {str(int(frame.timestamp_micro)): frame for frame in self._radar}
        self.T_radar_lidar = None
        self.remove_offset = remove_offset
        self._radar_offset = calib.radar_offset
        self.doppler = self._load_doppler(doppler_csv) if doppler_csv else None
        self.doppler_mode = doppler_mode
        self.doppler_ego_remove = False
        self.doppler_neighbors = int(doppler_neighbors)
        self.remove_doppler = remove_doppler
        self.remove_doppler_velocity = remove_doppler_velocity
        self._doppler_beta = float(calib.radar_doppler_beta) if remove_doppler else 0.0
        self._vel_knots = (_load_velocity_knots(velocity_csv)
                           if remove_doppler and remove_doppler_velocity == "gt" else None)
        self._ego_rows = (_load_ego_rows(str(Path(root) / seq_id / "media" / "doppler_velocities.csv"))
                          if remove_doppler and remove_doppler_velocity == "doppler" else None)
        self._est_cache = {}
        self._fid_pos = None
        self._ego = None
