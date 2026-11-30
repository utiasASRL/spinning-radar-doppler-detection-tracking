import numpy as np
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rafd.data import geometry as G
from rafd.eval.rotated_map import iou_matrix, eval_map


def sdk_gen_boundingbox(bbox, angle):
    """Verbatim from radiate_sdk vehicle_detection/train.py (ground-truth reference)."""
    theta = np.deg2rad(-angle)
    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta), np.cos(theta)]])
    points = np.array([[bbox[0], bbox[1]],
                       [bbox[0] + bbox[2], bbox[1]],
                       [bbox[0] + bbox[2], bbox[1] + bbox[3]],
                       [bbox[0], bbox[1] + bbox[3]]]).T
    cx = bbox[0] + bbox[2] / 2
    cy = bbox[1] + bbox[3] / 2
    T = np.array([[cx], [cy]])
    points = points - T
    points = np.matmul(R, points) + T
    return points.T  # (4,2) corners


def test_corners_match_sdk():
    for pos, ang in [([100, 200, 40, 20], 0), ([600, 500, 36, 24], 30),
                     ([300, 700, 50, 18], -47.5), ([10, 10, 5, 5], 123)]:
        box = G.parse_box(pos, ang)          # full-image (cx,cy,w,h,theta)
        mine = G.box_to_corners(box)
        ref = sdk_gen_boundingbox(pos, ang)
        assert np.allclose(mine, ref, atol=1e-6), (mine, ref)


def test_crop_filter():
    # box centered at radar (full 576,576) -> crop center (128,128), kept
    b = G.to_crop(G.parse_box([576 - 20, 576 - 10, 40, 20], 0))
    assert G.center_in_crop(b)
    assert abs(b[0] - 128) < 1e-6 and abs(b[1] - 128) < 1e-6
    # box far away (near image edge) -> dropped
    b2 = G.to_crop(G.parse_box([1000, 1000, 30, 30], 0))
    assert not G.center_in_crop(b2)


def test_iou_identity_and_disjoint():
    a = np.array([[128, 128, 40, 20, 0.0]])
    assert abs(iou_matrix(a, a)[0, 0] - 1.0) < 1e-6
    b = np.array([[10, 10, 8, 8, 0.0]])
    assert iou_matrix(a, b)[0, 0] == 0.0
    # half-overlap along x: two 40x20 boxes offset by 20 in x -> IoU = 20*20/(2*800-400)=0.333
    c = np.array([[128, 128, 40, 20, 0.0]])
    d = np.array([[148, 128, 40, 20, 0.0]])
    assert abs(iou_matrix(c, d)[0, 0] - (400.0 / 1200.0)) < 1e-6


def test_map_perfect_and_fp():
    gt = [np.array([[128, 128, 40, 20, 0.0], [60, 60, 30, 30, 0.0]])]
    # perfect predictions -> AP 1.0 at all thresholds
    preds = [{"boxes": gt[0].copy(), "scores": np.array([0.9, 0.8])}]
    res = eval_map(preds, gt)
    for t in (0.3, 0.5, 0.7):
        assert res[t] > 0.99, (t, res[t])
    # add a high-score false positive -> AP drops below 1
    preds2 = [{"boxes": np.vstack([gt[0], [[200, 200, 20, 20, 0.0]]]),
               "scores": np.array([0.9, 0.8, 0.95])}]
    res2 = eval_map(preds2, gt)
    assert res2[0.5] < res[0.5]


if __name__ == "__main__":
    test_corners_match_sdk()
    test_crop_filter()
    test_iou_identity_and_disjoint()
    test_map_perfect_and_fp()
    print("ALL GEOMETRY/EVAL TESTS PASSED")
