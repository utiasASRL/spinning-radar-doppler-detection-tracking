"""Ego-motion Doppler removal gate: per-azimuth remove_doppler_shift must reduce to
pyboreas Radar.remove_doppler for a constant velocity, shift rows the documented
direction (real range = measured - shift), and sample_sensor_velocity must lerp the
applanix knots (velocity per component, rotation through the relative rotation vector)."""
import numpy as np
import pytest

from radar_det.data.bev import BevGrid
from radar_det.data.radar import PngRadarClip
from radar_det.util.doppler import remove_doppler_shift, sample_sensor_velocity

BETA, RES = 0.049, 0.0596


def _fake_scan(num_az=400, num_bins=300, seed=0):
    rng = np.random.default_rng(seed)
    polar = rng.random((num_az, num_bins), dtype=np.float32)
    azimuths = (np.arange(num_az, dtype=np.float32) / num_az * 2 * np.pi).reshape(-1, 1)
    chirp_type = (np.arange(num_az) % 2 == 0).reshape(-1, 1)   # bool, as load_radar returns
    return polar, azimuths, chirp_type


def test_matches_pyboreas_for_constant_velocity():
    from pyboreas.data.sensors import Radar
    polar, azimuths, chirp_type = _fake_scan()
    radar = Radar("seq/radar/1000000.png")
    radar.polar, radar.azimuths, radar.chirp_type, radar.resolution = (
        polar.copy(), azimuths, chirp_type, RES)
    velocity_6 = np.array([15.0, 3.0, 0.2, 0.0, 0.0, 0.0]).reshape(6, 1)
    ref = radar.remove_doppler(BETA, velocity=velocity_6, in_place=False)

    out = remove_doppler_shift(polar, azimuths, chirp_type, RES, BETA, np.array([15.0, 3.0]))
    assert out.shape == polar.shape and out.dtype == polar.dtype
    assert np.allclose(out, ref, atol=1e-4)
    # a constant (M,2) per-azimuth velocity is the same correction
    per_az = np.tile([15.0, 3.0], (polar.shape[0], 1))
    assert np.array_equal(remove_doppler_shift(polar, azimuths, chirp_type, RES, BETA, per_az), out)


def test_shift_direction_and_shape():
    # up-chirp rows looking along +x with vx < 0: u = -vx > 0, shift = +3 bins, and the
    # correction SUBTRACTS the shift (real = measured - shift): spike moves to lower range.
    shift_bins = 3
    vx = -shift_bins * RES / BETA
    polar = np.zeros((4, 100), dtype=np.float32)
    polar[:, 50] = 1.0
    azimuths = np.zeros((4, 1))
    chirp_type = np.ones((4, 1), dtype=bool)
    out = remove_doppler_shift(polar, azimuths, chirp_type, RES, BETA, np.array([vx, 0.0]))
    assert int(np.argmax(out[0])) == 50 - shift_bins
    # down-chirp rows shift the opposite way
    out_down = remove_doppler_shift(polar, azimuths, np.zeros((4, 1), dtype=bool), RES, BETA,
                                    np.array([vx, 0.0]))
    assert int(np.argmax(out_down[0])) == 50 + shift_bins


def _rotz(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def test_sample_sensor_velocity_lerps_and_clamps():
    knot_ts = np.array([0, 250_000, 500_000])
    v_world = np.array([[10.0, 0, 0], [12.0, 0, 0], [14.0, 0, 0]])
    identity = np.stack([np.eye(3)] * 3)
    out = sample_sensor_velocity([0, 125_000, 900_000], knot_ts, v_world, identity)
    assert np.allclose(out, [[10, 0], [11, 0], [14, 0]])   # lerp; clamp past the last knot


def test_sample_sensor_velocity_rotates_into_sensor_frame():
    knot_ts = np.array([0, 250_000])
    v_world = np.array([[10.0, 0, 0], [10.0, 0, 0]])
    rot = np.stack([np.eye(3), _rotz(90)])
    out = sample_sensor_velocity([0, 125_000, 250_000], knot_ts, v_world, rot)
    root_half = np.sqrt(0.5)
    assert np.allclose(out[0], [10, 0], atol=1e-9)
    assert np.allclose(out[1], [10 * root_half, -10 * root_half], atol=1e-9)  # rotz(45)^T v
    assert np.allclose(out[2], [0, -10], atol=1e-9)                           # rotz(90)^T v


def test_png_clip_rejects_remove_doppler_without_sidecar():
    with pytest.raises(ValueError, match="velocity_csv"):
        PngRadarClip("/nonexistent", "seq", BevGrid(range_m=75.2, size=64), remove_doppler=True)


def test_rejects_unknown_velocity_source():
    with pytest.raises(ValueError, match="remove_doppler_velocity"):
        PngRadarClip("/nonexistent", "seq", BevGrid(range_m=75.2, size=64),
                     remove_doppler=True, remove_doppler_velocity="applanix")


def test_fit_ego_velocity_recovers_sinusoid():
    from radar_det.util.doppler import fit_ego_velocity
    from radar_det.util.doppler_extract import DEFAULT_CFG as CFG
    rng = np.random.default_rng(3)
    az = rng.uniform(0, 2 * np.pi, 380)
    vx, vy = 22.0, 1.5
    vel = vx * np.cos(az) + vy * np.sin(az) + rng.normal(0, 0.3, az.size)
    vel[:40] += 8.0                        # mover-like outliers; Cauchy IRLS must shrug them off
    vel[rng.integers(0, az.size, 5)] = np.nan   # NaN rows are dropped
    out = fit_ego_velocity(az, vel)
    # register_scan applies the hardware bias calibration on top of the raw fit
    expect = np.array([vx + vx * CFG.x_bias_slope + CFG.x_bias_intercept,
                       vy + vy * CFG.y_bias_slope + CFG.y_bias_intercept])
    assert np.allclose(out, expect, atol=0.15)


def test_interp_ego_knots():
    from radar_det.util.doppler import interp_ego_knots
    kt = np.array([0, 250_000])
    kv = np.array([[10.0, 0.0], [12.0, 2.0]])
    out = interp_ego_knots([0, 125_000, 250_000, 400_000], kt, kv)
    assert np.allclose(out, [[10, 0], [11, 1], [12, 2], [12, 2]])   # lerp; clamp past ends
    single = interp_ego_knots([0, 99], np.array([50]), np.array([[3.0, 4.0]]))
    assert np.allclose(single, [[3, 4], [3, 4]])


def test_velocity_sidecar_roundtrip(tmp_path):
    from radar_det.data.radar import VELOCITY_CSV_HEADER, _load_velocity_knots
    rng = np.random.default_rng(1)
    ts = np.array([2_000_000, 1_000_000, 3_000_000], dtype=np.int64)  # unsorted on purpose
    v_world = rng.normal(size=(3, 3))
    rot = rng.normal(size=(3, 3, 3))
    path = tmp_path / "seq.csv"
    with open(path, "w") as fh:
        fh.write(",".join(VELOCITY_CSV_HEADER) + "\n")
        for i in range(3):
            row = [str(ts[i])] + [repr(float(x)) for x in np.concatenate([v_world[i], rot[i].ravel()])]
            fh.write(",".join(row) + "\n")
    out_ts, out_v, out_rot = _load_velocity_knots(str(path))
    order = np.argsort(ts)
    assert np.array_equal(out_ts, ts[order])
    assert np.array_equal(out_v, v_world[order])       # repr round-trip is lossless
    assert np.array_equal(out_rot, rot[order])
