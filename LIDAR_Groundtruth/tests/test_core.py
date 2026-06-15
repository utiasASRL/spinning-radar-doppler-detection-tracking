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
    # yaw=+90deg swaps the footprint
    b = Boxes([[0, 0, 0, 4, 2, 1.5, np.pi / 2]])
    c = b.corners_bev()[0]
    # length axis now along y -> x-extent becomes +/-1, y-extent +/-2
    assert max(np.abs(c[:, 0])) == pytest.approx(1.0, abs=1e-6)
    assert max(np.abs(c[:, 1])) == pytest.approx(2.0, abs=1e-6)


def test_corners_bev_standard_ccw_heading():
    # yaw is the STANDARD CCW heading (detector convention): at +30deg the front
    # face midpoint must rotate counter-clockwise to (l/2*cos, l/2*sin).
    b = Boxes([[0, 0, 0, 4, 2, 1.5, np.pi / 6]])
    front_mid = b.corners_bev()[0][[0, 1]].mean(axis=0)
    assert front_mid == pytest.approx([2 * np.cos(np.pi / 6), 2 * np.sin(np.pi / 6)], abs=1e-6)


def test_gt_vs_pred_yaw_conventions():
    # GT (pyboreas, stored phi = phi_ol) and predictions (standard heading) are
    # opposite-sign: from_pyboreas(phi) must equal a prediction with yaw=-phi.
    from pyboreas.data.bounding_boxes import BoundingBoxes, BoundingBox
    from lidar_gt.util.transforms import yaw_to_rot
    phi = 0.7
    bbs = BoundingBoxes()
    bbs.bbs.append(BoundingBox(np.array([[5.0], [3.0], [0.0]]), np.array([[4.0], [2.0], [1.5]]),
                               yaw_to_rot(phi), "Car"))
    gt = Boxes.from_pyboreas(bbs)
    pred = Boxes([[5.0, 3.0, 0.0, 4.0, 2.0, 1.5, -phi]])
    assert gt.yaws[0] == pytest.approx(-phi, abs=1e-9)
    assert np.allclose(gt.corners_bev(), pred.corners_bev(), atol=1e-9)
    # and the corners must match pyboreas's own corner construction
    pybo = np.unique(np.round(bbs.bbs[0].pc.points[:, :2], 6), axis=0)
    mine = gt.corners_bev()[0]
    assert max(np.linalg.norm(pybo - c, axis=1).min() for c in mine) < 1e-6


def test_filter_by_score():
    b = Boxes(np.zeros((3, 7)), scores=[0.2, 0.6, 0.9])
    assert len(b.filter_by_score(0.5)) == 2


# ---- unit: tracks (velocity/filtering substrate) ---------------------------
def test_extract_tracks_groups_by_id_time_ordered():
    from lidar_gt.tracks import extract_tracks
    # two frames, track id 7 present in both (moving +1 in x), id 9 only in frame 2
    f1 = Boxes([[0, 0, 0, 4, 2, 1.5, 0.0]], scores=[0.9], track_ids=[7])
    f2 = Boxes([[1, 0, 0, 4, 2, 1.5, 0.0], [5, 5, 0, 4, 2, 1.5, 0.0]],
               scores=[0.8, 0.7], track_ids=[7, 9])
    tr = extract_tracks({"200": f2, "100": f1})           # deliberately out of order
    assert set(tr) == {7, 9}
    assert tr[7].frame_ids == ["100", "200"]              # time-ordered
    assert tr[7].boxes[:, 0].tolist() == [0.0, 1.0]
    assert len(tr[9]) == 1


# ---- unit: production config -----------------------------------------------
def test_ensemble_b_config_is_36_views():
    from lidar_gt.util.config import PipelineCfg
    cfg_path = os.path.join(os.path.dirname(__file__), "..", "configs", "ensemble_b.yaml")
    c = PipelineCfg.from_yaml(cfg_path)
    names = [h.name for h in c.detect.heads]
    assert len(names) == len(set(names)) == 6             # unique heads -> no eval_tag collision
    assert len(c.detect.heads) * len(c.detect.sweeps) * len(c.detect.tta) == 36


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
