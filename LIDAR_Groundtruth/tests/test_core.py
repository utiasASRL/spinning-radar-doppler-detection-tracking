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
def test_zfull_config_is_12_views():
    from lidar_gt.util.config import PipelineCfg
    cfg_path = os.path.join(os.path.dirname(__file__), "..", "configs", "zfull", "zfull_ms3d.yaml")
    c = PipelineCfg.all_from_yaml(cfg_path)[0]
    names = [h.name for h in c.detect.heads]
    assert len(names) == len(set(names)) == 2             # unique heads -> no eval_tag collision
    assert len(c.detect.heads) * len(c.detect.sweeps) * len(c.detect.tta) == 12


def test_zfull_config_expands_per_sequence():
    from lidar_gt.util.config import PipelineCfg
    cfg_path = os.path.join(os.path.dirname(__file__), "..", "configs", "zfull", "zfull_ms3d.yaml")
    cfgs = PipelineCfg.all_from_yaml(cfg_path)
    assert len(cfgs) == 28
    seqs = [c.data.sequence for c in cfgs]
    assert len(set(seqs)) == 28                           # unique -> no eval_tag/workdir collision
    assert not any("{" in s for c in cfgs
                   for s in (c.name, c.data.root, c.dataset.workdir,
                             c.fusion["save_dir"], c.export.dir, c.export.video))
    one = PipelineCfg.from_yaml(cfg_path, sequence=seqs[0])
    assert one.data.sequence == seqs[0]


# ---- unit: lidar-frame export ----------------------------------------------
def test_to_lidar_frame_undoes_rotation_yaw_and_shift(tmp_path):
    from lidar_gt.util import convert
    from lidar_gt.util.export import to_lidar_frame
    # one box, +90deg rotated frame, z carrying SHIFT_COOR, world velocity +x
    src = tmp_path / "in.csv"
    src.write_text(",".join(["frame"] + convert.COLS) + "\n"
                   "100,7,1.0,0.0,3.05,4.0,2.0,1.5,0.0,1,0.9,2.0,0.0\n")
    dst = tmp_path / "out.csv"
    to_lidar_frame(str(src), str(dst), {"100": np.eye(4)}, 90.0, 2.05)
    row = dst.read_text().splitlines()[1].split(",")
    x, y, z, yaw = float(row[2]), float(row[3]), float(row[4]), float(row[8])
    assert (x, y) == pytest.approx((0.0, -1.0), abs=1e-12)   # R(-90) @ (1,0)
    assert yaw == pytest.approx(np.deg2rad(90), abs=1e-12)   # -(0 - 90deg), pyboreas sign
    assert z == pytest.approx(1.0, abs=1e-12)                # 3.05 - 2.05
    assert (float(row[11]), float(row[12])) == pytest.approx((2.0, 0.0), abs=1e-12)  # identity pose


def test_ct_track_csv_drops_cls_and_still_loads(tmp_path):
    from lidar_gt.util.export import _drop_cls, load_csv_boxes
    src = tmp_path / "in.csv"
    src.write_text("frame,track_id,x,y,z,l,w,h,yaw,cls,score,vx,vy\n"
                   "100,7,1.0,2.0,-1.2,4.6,2.1,1.7,0.5,1,0.93,3.0,0.1\n")
    dst = tmp_path / "CT_TRACK_in.csv"
    _drop_cls(src, dst)
    assert dst.read_text().splitlines()[0] == "frame,track_id,x,y,z,l,w,h,yaw,score,vx,vy"
    # the loader is header-driven, so both schemas must give identical Boxes
    a, b = load_csv_boxes(str(src)), load_csv_boxes(str(dst))
    assert np.allclose(a["100"].boxes, b["100"].boxes)
    assert np.allclose(a["100"].scores, b["100"].scores)
    assert np.allclose(a["100"].velocities, b["100"].velocities)
    assert a["100"].boxes[0, 6] == pytest.approx(-0.5)      # phi_ol -> standard CCW


def test_csv_to_txt_covers_boxless_frames(tmp_path):
    from lidar_gt.util import convert
    src = tmp_path / "in.csv"
    src.write_text(",".join(["frame"] + convert.COLS) + "\n"
                   "100,7,1.0,2.0,3.0,4.0,2.0,1.5,0.5,1,0.9,0.0,0.0\n")
    d = convert.csv_to_txt(str(src), str(tmp_path / "labels"), frames=["100", "200"])
    assert sorted(os.listdir(d)) == ["100.txt", "200.txt"]
    assert open(os.path.join(d, "100.txt")).read().split() == \
        ["7", "1.0", "2.0", "3.0", "4.0", "2.0", "1.5", "0.5", "1", "0.9", "0.0", "0.0"]
    assert open(os.path.join(d, "200.txt")).read() == ""    # frame kept, no boxes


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
