"""Tests for viz/transfer_video.py: the segment picker and the label-CSV reader."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "LIDAR_Groundtruth", "src"))

from radar_det.viz.transfer_video import _read_csv, pick_segments  # noqa: E402


def test_pick_segments_hits_all_three_criteria():
    n, seg = 1000, 40
    fids = [str(i) for i in range(n)]
    counts = [0] * n
    counts[600:660] = [30] * 60                    # traffic burst
    speed = [5.0] * n
    speed[150:210] = [30.0] * 60                   # fast stretch
    picked = set(pick_segments(fids, counts, speed, 2, 2, 2, seg))
    assert any(str(i) in picked for i in range(600, 660)), "densest window missed"
    assert any(str(i) in picked for i in range(150, 210)), "fastest window missed"
    assert len(picked) <= 6 * seg
    # even picks cover early and late thirds of the clip
    idx = sorted(int(f) for f in picked)
    assert idx[0] < n // 3 and idx[-1] > 2 * n // 3


def test_pick_segments_short_clip_passthrough():
    fids = [str(i) for i in range(100)]
    assert pick_segments(fids, [0] * 100, [0.0] * 100, 2, 2, 2, 40) == fids


def test_pick_segments_ordered_unique():
    n = 2000
    fids = [str(i) for i in range(n)]
    rng = np.random.default_rng(0)
    picked = pick_segments(fids, list(rng.integers(0, 20, n)),
                           list(rng.uniform(0, 30, n)), 2, 2, 2, 40)
    idx = [int(f) for f in picked]
    assert idx == sorted(idx) and len(idx) == len(set(idx))


def test_read_csv_marker_and_yaw(tmp_path):
    p = tmp_path / "labels.csv"
    p.write_text("frame,track_id,x,y,z,l,w,h,yaw,score,vx,vy\n"
                 "111,7,1.0,2.0,0.5,4.0,2.0,1.5,0.25,0.9,3.0,-1.0\n"
                 "222,-1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0\n")
    out = _read_csv(str(p))
    assert out["222"] == []                        # marker row -> empty labelled frame
    (tid, x, y, z, l, w, h, yaw, score, vx, vy), = out["111"]
    assert (tid, x, y, z, l, w, h) == (7, 1.0, 2.0, 0.5, 4.0, 2.0, 1.5)
    assert yaw == pytest.approx(-0.25)             # boreas-style -> CCW
    assert (score, vx, vy) == (0.9, 3.0, -1.0)
