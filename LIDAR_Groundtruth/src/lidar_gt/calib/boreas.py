"""Boreas calibration loader.

Files in <seq>/calib/:
  T_camera_lidar.txt        — 4x4 lidar->camera extrinsic (camera frame: x-right, y-down, z-forward)
  P_camera.txt              — 4x4 K extended (intrinsic projection)
  camera0_intrinsics.yaml   — image_size, focal_length, principal_points, radial_distortion

We provide:
  - lidar2img:    4x4 matrix s.t. img_homog = lidar2img @ [x,y,z,1]^T (then divide by depth)
  - K, dist:      for cv2.undistort if you want to undistort the image first
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import yaml


@dataclass
class BoreasCalib:
    T_camera_lidar: np.ndarray   # (4, 4)
    P_camera: np.ndarray         # (4, 4)  — typically K extended with a 0-row/col
    K: np.ndarray                # (3, 3)  intrinsic matrix from yaml (more accurate than P_camera)
    dist: np.ndarray             # (5,) k1, k2, p1, p2, k3 (cv2 order)
    image_size: Tuple[int, int]  # (W, H)

    @property
    def lidar2img(self) -> np.ndarray:
        """4x4 matrix mapping homogeneous lidar points to homogeneous image points."""
        # Extend K to 4x4: [K 0 ; 0 0 0 1]
        K4 = np.eye(4)
        K4[:3, :3] = self.K
        return K4 @ self.T_camera_lidar

    @classmethod
    def from_calib_dir(cls, calib_dir: str | Path) -> "BoreasCalib":
        calib_dir = Path(calib_dir)
        T = _read_matrix(calib_dir / "T_camera_lidar.txt", 4, 4)
        P = _read_matrix(calib_dir / "P_camera.txt", 4, 4)
        with open(calib_dir / "camera0_intrinsics.yaml") as f:
            y = yaml.safe_load(f)
        fx, fy = y["focal_length"]
        cx, cy = y["principal_points"]
        K = np.array([[fx, 0, cx],
                      [0, fy, cy],
                      [0,  0,  1]], dtype=np.float64)
        rad = y.get("radial_distortion", [0.0, 0.0])
        tan = y.get("tangential_distortion", [0.0, 0.0])
        # OpenCV order: k1, k2, p1, p2, k3
        k1, k2 = (rad + [0.0])[:2]
        k3 = rad[2] if len(rad) > 2 else 0.0
        p1, p2 = (tan + [0.0])[:2]
        dist = np.array([k1, k2, p1, p2, k3], dtype=np.float64)
        W, H = y["image_size"]
        return cls(
            T_camera_lidar=T, P_camera=P, K=K, dist=dist, image_size=(int(W), int(H))
        )


def _read_matrix(path: Path, rows: int, cols: int) -> np.ndarray:
    vals = np.loadtxt(path)
    if vals.shape == (rows, cols):
        return vals.astype(np.float64)
    if vals.size == rows * cols:
        return vals.reshape(rows, cols).astype(np.float64)
    raise ValueError(f"Cannot reshape {path} (shape {vals.shape}) into ({rows},{cols})")
