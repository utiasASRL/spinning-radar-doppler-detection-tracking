"""Step 7 gate: BEV AP math — perfect/empty/ignore cases."""
import numpy as np

from lidar_gt.boxes import Boxes
from radar_det.eval.evaluator import bev_ap


def _b(rows):
    return Boxes(np.array(rows, dtype=float))


def test_perfect_detection_ap_one():
    gt = _b([[10, 5, 0, 4.6, 2, 1.7, 0.3], [-15, 8, 0, 5, 2.2, 1.7, -1.0]])
    pred = Boxes(gt.boxes.copy(), scores=np.array([0.9, 0.8]))
    assert bev_ap([(pred, gt, Boxes.empty())], 0.5)["AP"] > 0.99


def test_no_predictions_ap_zero():
    gt = _b([[10, 5, 0, 4.6, 2, 1.7, 0.3]])
    r = bev_ap([(Boxes.empty(), gt, Boxes.empty())], 0.5)
    assert r["AP"] == 0.0 and r["n_gt"] == 1


def test_prediction_on_ignore_not_a_false_positive():
    gt_pos = _b([[10, 5, 0, 4.6, 2, 1.7, 0.3]])
    gt_ign = _b([[30, -10, 0, 4.6, 2, 1.7, 0.0]])
    pred = Boxes(np.array([[10, 5, 0, 4.6, 2, 1.7, 0.3],
                           [30, -10, 0, 4.6, 2, 1.7, 0.0]], float),
                 scores=np.array([0.9, 0.8]))
    r = bev_ap([(pred, gt_pos, gt_ign)], 0.5)
    assert r["AP"] > 0.99 and r["fp"] == 0  # ignore-matched pred dropped
