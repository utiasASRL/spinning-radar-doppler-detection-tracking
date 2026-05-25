"""Rotations and rigid transforms — single source of truth, consistent with pyboreas.

The Boreas / pyboreas yaw convention (Tim's robotics convention) is:

    C(phi) = [[cos phi,  sin phi, 0],
              [-sin phi, cos phi, 0],
              [0, 0, 1]]                       (= yawPitchRollToRot(phi, 0, 0))

A box corner in the lidar frame is  c_l = o_l + C_lo @ c_o, where C_lo is built
from the stored yaw via this convention. (The legacy viz used the transpose of
this — the +phi/-phi sign bug that made turning cars rotate the wrong way.)

We delegate the matrix construction to pyboreas so there is exactly one
definition in the codebase.
"""
from __future__ import annotations
import numpy as np
from pyboreas.utils.utils import yawPitchRollToRot, rotToYawPitchRoll, get_transform2


def yaw_to_rot(yaw: float) -> np.ndarray:
    """(3,3) rotation from a scalar yaw, in the canonical Boreas convention."""
    return yawPitchRollToRot(float(yaw), 0.0, 0.0)


def rot_to_yaw(C: np.ndarray) -> float:
    """Inverse of :func:`yaw_to_rot` — recover scalar yaw from a 3x3 rotation."""
    y, _, _ = rotToYawPitchRoll(np.asarray(C, dtype=np.float64))
    return float(y)


def yaw_to_rot2d(yaw: float) -> np.ndarray:
    """(2,2) BEV rotation block, canonical convention."""
    return yaw_to_rot(yaw)[:2, :2]


def se3(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Build a 4x4 homogeneous transform from a 3x3 rotation and 3-vector."""
    return get_transform2(np.asarray(R, dtype=np.float64),
                          np.asarray(t, dtype=np.float64).reshape(3, 1))


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 4x4 transform to (N,3) points. Returns (N,3)."""
    pts = np.asarray(pts, dtype=np.float64)
    h = np.concatenate([pts[:, :3], np.ones((pts.shape[0], 1))], axis=1)
    return (h @ np.asarray(T, dtype=np.float64).T)[:, :3]
