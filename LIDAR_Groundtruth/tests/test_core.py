"""Core unit + integration tests for the lidar_gt deep modules.

Unit tests (no data) always run. Integration tests load one real Boreas frame and
are skipped if the dataset isn't present.
"""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from lidar_gt.boxes import Boxes
from lidar_gt.util.transforms import yaw_to_rot, rot_to_yaw

DATA = "/raid/exi/"
HAS_DATA = os.path.isdir(os.path.join(DATA, "boreas-objects-v1"))


# ---- unit: transforms ------------------------------------------------------
@pytest.mark.parametrize("phi", [0.0, 0.5, -1.2, 3.0, -3.1])
def test_yaw_roundtrip(phi):
    assert abs(((rot_to_yaw(yaw_to_rot(phi)) - phi + np.pi) % (2 * np.pi)) - np.pi) < 1e-9


# ---- unit: box geometry ----------------------------------------------------
def test_corners_bev_axis_aligned():
    # a 4x2 box at origin, yaw=0 -> corners at (+-2, +-1)
    b = Boxes([[0, 0, 0, 4, 2, 1.5, 0.0]])
    c = b.corners_bev()[0]
    assert set(np.round(np.unique(c[:, 0]), 3)) == {-2.0, 2.0}
    assert set(np.round(np.unique(c[:, 1]), 3)) == {-1.0, 1.0}


def test_corners_bev_yaw_90():
    # yaw=+90deg (canonical/pyboreas convention rotates clockwise) swaps the footprint
    b = Boxes([[0, 0, 0, 4, 2, 1.5, np.pi / 2]])
    c = b.corners_bev()[0]
    # length axis now along y -> x-extent becomes +/-1, y-extent +/-2
    assert max(np.abs(c[:, 0])) == pytest.approx(1.0, abs=1e-6)
    assert max(np.abs(c[:, 1])) == pytest.approx(2.0, abs=1e-6)


def test_filter_by_score():
    b = Boxes(np.zeros((3, 7)), scores=[0.2, 0.6, 0.9])
    assert len(b.filter_by_score(0.5)) == 2


# ---- integration: pyboreas-backed loading + eval ---------------------------
@pytest.mark.skipif(not HAS_DATA, reason="boreas-objects-v1 not present")
def test_boxes_match_pyboreas_and_eval_perfect():
    from lidar_gt.data import BoreasData
    from lidar_gt.eval import Evaluator
    d = BoreasData(DATA, "boreas-objects-v1", 1598990052112791, 1598990071610029, require_gt=True)
    fids = d.frame_ids()[:10]
    gt = {f: d.gt_boxes(f) for f in fids}
    # corners match pyboreas (yaw convention correct)
    from pyboreas import BoreasDataset
    from pyboreas.data.splits import obj_sample
    seq = BoreasDataset(DATA, split=obj_sample, labelFolder="labels_detection", verbose=False).sequences[0]
    seq.filter_frames_gt(); seq.synchronize_frames("lidar")
    bbs = seq.lidar_frames[5].get_bounding_boxes()
    B = Boxes.from_pyboreas(bbs)
    mine = B.corners_bev()
    for i, bb in enumerate(bbs.bbs):
        pybo = np.unique(np.round(bb.pc.points[:, :2], 4), axis=0)
        assert max(np.linalg.norm(pybo - c, axis=1).min() for c in mine[i]) < 1e-3
    # GT-vs-GT eval is perfect
    ev = Evaluator(classes=("Car",))
    assert ev.detection(gt, gt)["Car"]["mAP"] == pytest.approx(100.0, abs=1e-3)
