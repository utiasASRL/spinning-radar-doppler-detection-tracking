"""Rotations and rigid transforms — single source of truth, consistent with pyboreas.

The Boreas / pyboreas yaw convention (Tim's robotics convention) is:

    C(phi) = [[cos phi,  sin phi, 0],
              [-sin phi, cos phi, 0],
              [0, 0, 1]]                       (= yawPitchRollToRot(phi, 0, 0))

Note C(phi) = CCW(-phi): pyboreas's stored phi is the NEGATIVE of the standard
CCW heading used by detectors (OpenPCDet/mmdet3d/MS3D). `Boxes` stores the
standard heading and converts at the pyboreas boundary: C_lo = CCW(heading)
= yaw_to_rot(-heading). stored phi is phi_ol, not phi_lo.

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


def rot_z(deg: float) -> np.ndarray:
    """4x4 rotation about +z by ``deg`` degrees, standard CCW (the box-heading
    convention). Used to put the cloud into the vehicle-aligned frame before
    detection and to undo it afterwards; the sign matches `Boxes.transform`, so
    ``Boxes.transform(rot_z(-deg))`` exactly inverts a +deg point rotation."""
    a = np.deg2rad(float(deg))
    c, s = np.cos(a), np.sin(a)
    T = np.eye(4)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    return T


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 4x4 transform to (N,3) points. Returns (N,3)."""
    pts = np.asarray(pts, dtype=np.float64)
    h = np.concatenate([pts[:, :3], np.ones((pts.shape[0], 1))], axis=1)
    return (h @ np.asarray(T, dtype=np.float64).T)[:, :3]
