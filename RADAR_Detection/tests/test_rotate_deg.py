"""RadarLabeler.rotate_deg undoes the upstream +deg vehicle-align rotation.

The rotated final_ps (e.g. boreas_route_full_rot45, rotate_deg=42.5) stores boxes
in the +deg-rotated lidar frame; the labeler must rotate -deg back to the physical
lidar frame before the lidar->radar transform. Pure unit test (no on-disk data):
build the labeler via __new__ since _gt_boxes_lidar only reads _ps and rotate_deg.
"""
import numpy as np

from lidar_gt.boxes import Boxes
from lidar_gt.util.transforms import rot_z
from radar_det.data.labels import RadarLabeler


def _labeler(ps, rotate_deg):
    lab = object.__new__(RadarLabeler)
    lab._ps = ps
    lab.rotate_deg = rotate_deg
    return lab


def _ps_row(boxes7, cls, score):
    return {"123": {"gt_boxes": np.hstack([boxes7, [[cls, score]]])}}  # (1,9)


def test_rotate_deg_recovers_physical_lidar_frame():
    phys = np.array([[10.0, 4.0, 0.0, 4.0, 2.0, 1.5, np.deg2rad(20)]])
    rotated = Boxes(phys.copy()).transform(rot_z(42.5)).boxes        # simulate upstream +42.5
    boxes, ignore = _labeler(_ps_row(rotated, 1.0, 0.9), 42.5)._gt_boxes_lidar(123)
    assert np.allclose(boxes.boxes, phys, atol=1e-6)                 # un-rotated back to physical
    assert bool(ignore[0]) is False                                 # class +1 -> not ignored


def test_rotate_deg_zero_is_passthrough():
    phys = np.array([[10.0, 4.0, 0.0, 4.0, 2.0, 1.5, np.deg2rad(20)]])
    boxes, ignore = _labeler(_ps_row(phys, -1.0, 0.4), 0.0)._gt_boxes_lidar(123)
    assert np.allclose(boxes.boxes, phys, atol=1e-9)                 # unchanged
    assert bool(ignore[0]) is True                                  # class -1 -> ignore
