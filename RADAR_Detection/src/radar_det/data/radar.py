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

_TS_MAX = 9_999_999_999_999_999


class RadarClip:
    def __init__(self, root: str, seq_id: str, grid: BevGrid):
        dataset = BoreasDataset(root, split=[[seq_id, 0, _TS_MAX]], verbose=False)
        self.seq = dataset.sequences[0]
        self.grid = grid
        self._radar = self.seq.radar_frames
        self._by_id = {str(int(frame.timestamp_micro)): frame for frame in self._radar}
        self.T_radar_lidar = np.asarray(self.seq.calib.T_radar_lidar, dtype=np.float64)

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
    def bev_image(self, frame_id: str) -> np.ndarray:
        """(size, size) float32 BEV power image in [0, 1], ego at centre."""
        frame = self._frame(frame_id)
        frame.load_data()
        cartesian = frame.polar_to_cart(self.grid.resolution, self.grid.size, in_place=False)
        frame.polar = None  # free the polar buffer
        cartesian = np.asarray(cartesian, dtype=np.float32)
        peak = float(cartesian.max())
        if peak > 1.0:  # pyboreas may hand back uint8-scaled power
            cartesian /= 255.0 if peak > 1.5 else peak
        return cartesian

    def pose(self, frame_id: str) -> np.ndarray:
        """4x4 T_world_radar for this frame."""
        return np.asarray(self._frame(frame_id).pose, dtype=np.float64)
