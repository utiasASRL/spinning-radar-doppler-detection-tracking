"""Tests for the lidar->radar transfer stage (transfer.py).

All synthetic — no dataset needed. The whole module depends on ct_track (and its
pysteam/pylgmath), so everything is skipped where that isn't installed (it lives
in the ms3d env).
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
pytest.importorskip("ct_track")

from ct_track.data_types import Box, TrackSet  # noqa: E402
from lidar_gt.transfer import (AzimuthClock, PoseInterp, new_stats,  # noqa: E402
                               transfer_frame, write_labels, write_radar_csv,
                               HEADER, RADAR_COLS)

QCD = np.array([2.0, 0.1, 0.1, 0.1, 0.1, 0.1])
AZ0, AZ1 = 0.0123, 6.2798  # first/last azimuth, as in real Boreas scans


def _clock(r1, r2, n=400):
    az = np.linspace(AZ0, AZ1, n)
    return AzimuthClock(az, np.linspace(r1, r2, n) * 1e6)


def _pose(x=0.0, y=0.0, yaw=0.0):
    T = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = [x, y, 0.0]
    return T


def _static_interp():
    """Ego fixed at the origin, radar frame == world frame."""
    return PoseInterp({0: np.eye(4), 10_000_000: np.eye(4)}, np.eye(4))


def _add_track(tracks, tid, t0, xy, v=(0.0, 0.0), n=4, dt=0.1):
    """Straight-line world-frame track: first box at t0 (s) at `xy`, velocity `v`
    (world m/s, heading = +x), n boxes dt apart. Rebuilds its trajectory."""
    for i in range(n):
        T = _pose(xy[0] + v[0] * i * dt, xy[1] + v[1] * i * dt)
        tracks.add_box(str(tid), Box(timestamp=t0 + i * dt, pose=T,
                                     velocity=np.array([v[0], v[1], 0, 0, 0, 0], dtype=float),
                                     lwh=(4.0, 2.0, 1.5), score=0.9))
    tracks.tracks[str(tid)].rebuild_trajectory(QCD)
    return tracks


# ---- azimuth clock ----------------------------------------------------------
def test_clock_linear_and_ends():
    c = _clock(100.0, 100.249)
    assert c.r1 == pytest.approx(100.0) and c.r2 == pytest.approx(100.249)
    assert c.t(AZ0) == pytest.approx(100.0)
    assert c.t(AZ1) == pytest.approx(100.249)
    mid_az = 0.5 * (AZ0 + AZ1)
    assert c.t(mid_az) == pytest.approx(100.1245, abs=1e-3)


def test_clock_wrap_sector_clamps():
    c = _clock(100.0, 100.249)
    assert c.t(0.0) == pytest.approx(c.r1)      # below first azimuth
    assert c.t(6.283) == pytest.approx(c.r2)    # above last azimuth


def test_seam_average_is_scan_midpoint():
    """A box azimuth path crossing 0/2pi -> t1, t2 at opposite scan ends -> the
    average lands at the scan midpoint (the wrap-torn-object compromise)."""
    c = _clock(100.0, 100.249)
    t = 0.5 * (c.t(6.26) + c.t(0.03))
    assert t == pytest.approx(100.1245, abs=2e-3)


# ---- pose interpolation -----------------------------------------------------
def test_pose_interp_lerp_and_extrapolation():
    interp = PoseInterp({0: _pose(0.0), 1_000_000: _pose(10.0)}, np.eye(4))
    assert interp(0.5)[:3, 3] == pytest.approx([5.0, 0.0, 0.0])
    assert interp(1.2)[:3, 3] == pytest.approx([12.0, 0.0, 0.0])   # past the end
    assert interp(-0.2)[:3, 3] == pytest.approx([-2.0, 0.0, 0.0])  # before the start


def test_pose_interp_rotation_slerp():
    interp = PoseInterp({0: _pose(), 1_000_000: _pose(yaw=np.pi / 2)}, np.eye(4))
    R = interp(0.5)[:3, :3]
    assert np.arctan2(R[1, 0], R[0, 0]) == pytest.approx(np.pi / 4)


def test_pose_interp_composes_extrinsic():
    T_lr = _pose(yaw=0.3)
    interp = PoseInterp({0: _pose(1.0), 1_000_000: _pose(1.0)}, T_lr)
    assert np.allclose(interp(0.5), _pose(1.0) @ T_lr)


# ---- candidate selection ----------------------------------------------------
def test_five_queries_catch_min_track_anywhere():
    """A minimum (2-box, 0.1 s) track overlapping the scan window is caught by the
    5-point subset_at_time union wherever its span sits."""
    r1, r2 = 100.0, 100.249
    for start in np.arange(99.95, 100.24, 0.01):
        tracks = _add_track(TrackSet(), 7, start, (0.0, 10.0), n=2)
        ids = set()
        for q in np.linspace(r1, r2, 5):
            ids.update(tracks.subset_at_time(float(q)).tracks)
        assert "7" in ids, f"2-box track starting at {start:.2f} missed"


# ---- the per-frame transfer -------------------------------------------------
def test_transfer_emits_box_at_swept_position():
    clock = _clock(100.0, 100.249)
    tracks = _add_track(TrackSet(), 3, 99.9, (0.0, 10.0), n=6)  # static, spans window
    stats = new_stats()
    rows = transfer_frame(clock, tracks, _static_interp(), clip_lo=99.0, clip_hi=101.0,
                          range_m=75.2, n_queries=5, stats=stats)
    assert len(rows) == 1
    tid, x, y, z, l, w, h, yaw, score, vx, vy = rows[0]
    assert (tid, l, w, h, score) == (3, 4.0, 2.0, 1.5, pytest.approx(0.9))
    assert (x, y) == (pytest.approx(0.0, abs=1e-6), pytest.approx(10.0, abs=1e-6))
    assert yaw == pytest.approx(0.0, abs=1e-6) and (vx, vy) == (0.0, 0.0)
    # theta = pi/2 -> swept about a quarter into the scan
    assert stats["dt_mid"][0] == pytest.approx(-0.0625, abs=0.005)


def test_transfer_moving_box_sampled_at_sweep_time():
    """A mover is placed where it was at ITS sweep time, not at the frame mid."""
    clock = _clock(100.0, 100.249)
    v = 10.0  # m/s along +x
    tracks = _add_track(TrackSet(), 4, 99.9, (0.0, 10.0), v=(v, 0.0), n=6)
    stats = new_stats()
    rows = transfer_frame(clock, tracks, _static_interp(), 99.0, 101.0, 75.2, 5, stats)
    t = stats["dt_mid"][0] + 0.5 * (clock.r1 + clock.r2)
    assert rows[0][1] == pytest.approx((t - 99.9) * v, abs=0.05)


def test_no_tails_drops_out_of_span_sweep():
    """Track dies early in the scan but its azimuth is swept near the scan end ->
    t is outside the observed span -> dropped (no tails)."""
    clock = _clock(100.0, 100.249)
    tracks = _add_track(TrackSet(), 5, 99.72, (10.0, -0.5), n=4)  # ends 100.02; theta ~ 6.23
    stats = new_stats()
    rows = transfer_frame(clock, tracks, _static_interp(), clip_lo=99.0, clip_hi=101.0,
                          range_m=75.2, n_queries=5, stats=stats)
    assert rows == [] and stats["no_tails"] == 1


def test_clip_edge_slack_extrapolates():
    """Same geometry at the clip start: the scan overhangs the clip, the track is
    alive at the clip's first lidar frame -> back-extrapolated, not dropped."""
    clock = _clock(99.95, 100.199)
    clip_lo = 100.05
    tracks = _add_track(TrackSet(), 6, clip_lo, (10.0, 0.5), n=4)  # theta ~ 0.05 -> swept ~r1
    stats = new_stats()
    rows = transfer_frame(clock, tracks, _static_interp(), clip_lo=clip_lo, clip_hi=101.0,
                          range_m=75.2, n_queries=5, stats=stats)
    assert len(rows) == 1 and stats["edge_extrapolated"] == 1 and stats["no_tails"] == 0


def test_crop_drops_centroid_outside_square():
    clock = _clock(100.0, 100.249)
    tracks = _add_track(TrackSet(), 8, 99.9, (100.0, 3.0), n=6)
    stats = new_stats()
    rows = transfer_frame(clock, tracks, _static_interp(), 99.0, 101.0, 75.2, 5, stats)
    assert rows == [] and stats["cropped"] == 1


def test_yaw_is_boreas_sign():
    """A box heading +y in the radar frame (CCW +pi/2) is written as -pi/2."""
    clock = _clock(100.0, 100.249)
    tracks = TrackSet()
    for i in range(6):
        tracks.add_box("9", Box(timestamp=99.9 + i * 0.1, pose=_pose(0.0, 10.0, np.pi / 2),
                                velocity=np.zeros(6), lwh=(4.0, 2.0, 1.5), score=0.9))
    tracks.tracks["9"].rebuild_trajectory(QCD)
    rows = transfer_frame(clock, tracks, _static_interp(), 99.0, 101.0, 75.2, 5, new_stats())
    assert rows[0][7] == pytest.approx(-np.pi / 2, abs=1e-6)


# ---- writers ----------------------------------------------------------------
def test_csv_and_txt_round_trip(tmp_path):
    frames = [("111", [(5, 1.0, 2.0, 0.5, 4.0, 2.0, 1.5, -0.3, 0.9, 3.0, 0.1)]),
              ("222", [])]
    csv_path = tmp_path / "radar.csv"
    # both frames are labelled, so the count is 2, but the empty one writes no row
    assert write_radar_csv(str(csv_path), frames) == 2
    lines = csv_path.read_text().splitlines()
    assert lines[0].split(",") == HEADER and len(lines) == 2
    tok = lines[1].split(",")
    assert tok[0] == "111" and int(tok[1]) == 5
    assert [float(v) for v in tok[2:]] == pytest.approx(
        [1.0, 2.0, 0.5, 4.0, 2.0, 1.5, -0.3, 0.9, 3.0, 0.1])
    assert "222" not in csv_path.read_text()          # empty frame: no row, no -1 marker

    txt_dir = tmp_path / "labels_radar"
    write_labels(str(txt_dir), frames)
    body = (txt_dir / "111.txt").read_text().split()
    assert len(body) == len(RADAR_COLS) and int(body[0]) == 5
    assert (txt_dir / "222.txt").read_text() == ""  # empty frame -> empty file, no marker
