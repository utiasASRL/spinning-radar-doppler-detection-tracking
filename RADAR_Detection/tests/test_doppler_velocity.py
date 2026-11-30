"""Adversarial tests for the per-vehicle Doppler velocity estimator.

These target the ways this specific algorithm goes wrong, not its happy path:
the scan seam, the view gate, false-positive boxes, and the NaN contract that keeps
"no information" from being read as "not moving".
"""
import numpy as np
import pytest

from radar_det.util.doppler_velocity import (GATE_DEG, SIGN, box_sector, elect,
                                             longitudinal_to_radar_xy, project,
                                             sector_row_blocks)


# ---- the NaN contract -------------------------------------------------------

def test_nan_becomes_zero_not_propagated():
    """Unestimable MUST become [0,0] -- the lidar-matching prior -- never NaN, which
    would poison MCTrack's Kalman state irrecoverably."""
    out = longitudinal_to_radar_xy(np.array([12.0, np.nan, -3.0]), np.zeros(3))
    assert np.isfinite(out).all()
    assert out[1].tolist() == [0.0, 0.0]
    np.testing.assert_allclose(out[0], [12.0, 0.0])
    np.testing.assert_allclose(out[2], [-3.0, 0.0])


def test_longitudinal_projects_along_heading():
    """Velocity is asserted along the vehicle's own heading (non-holonomic), so a car
    heading +90 deg moving at 10 m/s must be [0, 10], not [10, 0]."""
    out = longitudinal_to_radar_xy(np.array([10.0]), np.array([np.pi / 2]))
    np.testing.assert_allclose(out[0], [0.0, 10.0], atol=1e-9)


# ---- the view gate ----------------------------------------------------------

def test_view_gate_rejects_pure_cross_traffic():
    """A vehicle crossing exactly perpendicular to the beam has NO radial component of
    its longitudinal motion; dividing by cos would explode. Must return NaN, not a huge
    number."""
    theta = np.array([0.0, 0.01, -0.01])
    yaw = np.pi / 2                       # 90 deg off radial, past the 75 deg gate
    assert np.isnan(project(np.array([1.0, 1.0, 1.0]), theta, yaw))


def test_view_gate_boundary_is_75_degrees():
    theta = np.zeros(3)
    inside = np.radians(GATE_DEG - 1.0)
    outside = np.radians(GATE_DEG + 1.0)
    assert np.isfinite(project(np.array([1.0, 1.0, 1.0]), theta, inside))
    assert np.isnan(project(np.array([1.0, 1.0, 1.0]), theta, outside))


def test_projection_recovers_known_longitudinal_speed():
    """Head-on geometry: radial measurement u == SIGN * longitudinal speed."""
    v_long = 12.0
    theta = np.array([0.0, 0.02, -0.02])
    yaw = 0.0
    u = SIGN * v_long * np.cos(theta - yaw)
    np.testing.assert_allclose(project(u, theta, yaw), v_long, rtol=1e-9)


# ---- the scan seam ----------------------------------------------------------

def test_sector_never_bridges_the_scan_seam():
    """Rows M-1 and 0 are a full rotation (~0.25 s) apart in time. Pairing them would
    read a quarter-second displacement as an adjacent-pair shift -- a ~4x velocity
    error. A sector straddling 0 rad must come back as TWO blocks."""
    az = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    blocks = sector_row_blocks(az, -0.05, 0.05)         # straddles the seam
    assert len(blocks) == 2, f"seam-straddling sector must split, got {blocks}"
    for a, b in blocks:
        assert 0 <= a < b <= len(az)
    # and no block may contain both the last and first row
    assert not any(a == 0 and b == len(az) for a, b in blocks)


def test_full_circle_sector_is_one_block():
    az = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    assert sector_row_blocks(az, 0.0, 2 * np.pi + 0.1) == [(0, 400)]


def test_sector_outside_scan_returns_nothing():
    az = np.linspace(0.0, 1.0, 50)
    assert sector_row_blocks(az, 2.0, 2.5) == []


# ---- box geometry -----------------------------------------------------------

def test_box_sector_contains_the_box():
    x, y, l, w, yaw = 30.0, 10.0, 4.6, 2.1, 0.4
    az_lo, az_hi, r_lo, r_hi = box_sector(x, y, l, w, yaw, buf=0.0)
    ca, sa = np.cos(yaw), np.sin(yaw)
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx = x + sx * ca * l / 2 - sy * sa * w / 2
            cy = y + sx * sa * l / 2 + sy * ca * w / 2
            r = np.hypot(cx, cy)
            a = np.arctan2(cy, cx)
            assert r_lo - 1e-9 <= r <= r_hi + 1e-9
            assert az_lo - 1e-9 <= a <= az_hi + 1e-9


def test_buffer_widens_the_sector():
    a0 = box_sector(30.0, 10.0, 4.6, 2.1, 0.4, buf=0.0)
    a1 = box_sector(30.0, 10.0, 4.6, 2.1, 0.4, buf=1.0)
    assert a1[0] < a0[0] and a1[1] > a0[1]
    assert a1[2] < a0[2] and a1[3] > a0[3]


def test_box_behind_ego_does_not_wrap():
    """A box near +-pi must not produce a sector spanning almost the whole scan."""
    az_lo, az_hi, _, _ = box_sector(-30.0, 0.2, 4.6, 2.1, 0.0, buf=1.0)
    assert az_hi - az_lo < 0.5, f"sector spans {az_hi - az_lo:.3f} rad -- wrapped"


# ---- the election -----------------------------------------------------------

def test_election_picks_the_consensus_not_the_outlier():
    """Three azimuths agree on 10 m/s, one is a 40 m/s clutter peak that happens to
    score highest. The consensus must win."""
    pool = np.array([[10.0, 40.0], [10.1, 41.0], [9.9, 39.0], [40.5, 10.2]])
    chosen, votes = elect(pool, [pool[:, 0]], thr=3.0)
    assert votes >= 3
    np.testing.assert_allclose(chosen[:3], [10.0, 10.1, 9.9])


def test_election_on_empty_pool_is_nan_not_crash():
    pool = np.full((4, 3), np.nan)
    chosen, votes = elect(pool, [pool[:, 0]], thr=3.0)
    assert votes == 0 and np.isnan(chosen).all()


def test_static_vehicle_elects_near_zero():
    pool = np.array([[0.05, 30.0], [-0.02, -28.0], [0.01, 25.0], [0.0, 31.0]])
    chosen, _ = elect(pool, [pool[:, 0]], thr=3.0)
    assert np.nanmax(np.abs(chosen)) < 1.0


# ---- the deadband -----------------------------------------------------------

def test_deadband_zeroes_estimator_noise_on_parked_cars():
    """A parked car reads as ~1 m/s of noise, not 0.00. Asserting a stationary vehicle
    is drifting is worse than asserting nothing, so small speeds snap to EXACTLY zero."""
    out = longitudinal_to_radar_xy(np.array([0.9, -1.4, 1.99]), np.zeros(3))
    assert (out == 0.0).all()


def test_deadband_leaves_real_motion_untouched():
    out = longitudinal_to_radar_xy(np.array([2.01, 12.0, -30.0]), np.zeros(3))
    np.testing.assert_allclose(out[:, 0], [2.01, 12.0, -30.0])


def test_deadband_is_overridable():
    v = np.array([1.0])
    assert longitudinal_to_radar_xy(v, np.zeros(1), deadband=0.0)[0, 0] == 1.0
    assert longitudinal_to_radar_xy(v, np.zeros(1), deadband=5.0)[0, 0] == 0.0
