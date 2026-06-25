"""Heading transform under rotation vs z-flip reflection (the radar<-lidar extrinsic).

Guards against the additive-yaw bug: Boxes.transform offsets the heading, which is
only correct for a proper yaw rotation. The radar extrinsic has a z-flip (xy block is
a reflection), where heading must reflect (theta -> phi - theta), not offset.
"""
import numpy as np

from lidar_gt.boxes import Boxes
from radar_det.data.labels import _boxes_to_frame


def _box(yaw_deg):
    return Boxes(np.array([[1.0, 2.0, 0, 4.0, 2.0, 1.5, np.deg2rad(yaw_deg)]]))


def _angdiff(a, b):
    return abs(((a - b + np.pi) % (2 * np.pi)) - np.pi)


def test_pure_yaw_rotation_is_additive():
    th = np.deg2rad(30)
    T = np.eye(4)
    T[:3, :3] = [[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]]
    out = _boxes_to_frame(_box(10), T)
    assert _angdiff(out.boxes[0, 6], np.deg2rad(40)) < 1e-9  # 10 + 30


def test_zflip_reflection_reflects_heading():
    R = np.array([[0.675, 0.738, 0], [0.738, -0.675, 0], [0, 0, -1.0]])
    T = np.eye(4); T[:3, :3] = R
    phi = np.arctan2(0.738, 0.675)
    expect = phi - np.deg2rad(10)                      # reflection: theta -> phi - theta
    assert _angdiff(_boxes_to_frame(_box(10), T).boxes[0, 6], expect) < 1e-6
    # the old additive path (Boxes.transform) gets the mirrored (wrong) heading
    assert _angdiff(_box(10).transform(T).boxes[0, 6], expect) > 0.1
