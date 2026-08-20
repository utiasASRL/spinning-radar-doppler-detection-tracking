"""Doppler extraction port gates: PNG parsing roundtrip, Cen filter behavior,
the correlation-shift -> velocity conversion (sign per chirp, 0.436 m/s quantum),
row-subset (annular sector) invariance, and the two RANSAC/IRLS fit models
(2-param ego on a full sweep, 1-param const on a narrow sector)."""
from dataclasses import replace

import numpy as np
import pytest

from radar_det.util.doppler_extract import (
    DEFAULT_CFG, DopplerScan, cen_filter, extract_doppler, filter_scan,
    get_sector_velocity, load_radar, ransac_scan, register_scan, write_doppler_csv)

QUANTUM = DEFAULT_CFG.radar_res / (2 * DEFAULT_CFG.beta)  # one-pixel-shift velocity


def _bumpy_row(width, centers, sigma=3.0):
    x = np.arange(width, dtype=np.float32)
    row = np.zeros(width, dtype=np.float32)
    for c in centers:
        row += np.exp(-0.5 * ((x - c) / sigma) ** 2).astype(np.float32)
    return row


def _synthetic_png(num_az=8, width=300, ts0=1_700_000_000_000_000, seed=0):
    """uint8 radar-PNG-format array with parseable metadata + bumpy power rows."""
    rng = np.random.default_rng(seed)
    img = np.zeros((num_az, 11 + width), dtype=np.uint8)
    ts = ts0 + np.arange(num_az, dtype=np.int64) * 625
    img[:, :8] = ts.view(np.uint8).reshape(num_az, 8)
    enc = (np.arange(num_az) * 14).astype(np.uint16)
    img[:, 8:10] = enc.view(np.uint8).reshape(num_az, 2)
    img[:, 10] = np.where(np.arange(num_az) % 2 == 0, 255, 0)
    power = np.stack([_bumpy_row(width, [150, 200, 250]) for _ in range(num_az)])
    power += rng.random((num_az, width), dtype=np.float32) * 0.05
    img[:, 11:] = np.clip(power * 255, 0, 255).astype(np.uint8)
    return img, ts


def test_load_radar_roundtrip():
    img, ts = _synthetic_png()
    timestamps, azimuths, chirps, fft = load_radar(img)
    assert np.array_equal(timestamps, ts)
    assert np.allclose(azimuths, np.arange(8) * 14 * 2 * np.pi / 5600)
    assert np.array_equal(chirps, np.arange(8) % 2 == 0)
    assert fft.shape == (8, 300) and fft.dtype == np.float32
    assert fft.max() <= 1.0 and fft.max() > 0.9


def test_cen_filter_keeps_peaks_zeroes_noise():
    rng = np.random.default_rng(1)
    row = rng.random(1000, dtype=np.float32) * 0.05
    row[500:506] += 1.0
    out = cen_filter(row)
    assert out[np.abs(np.arange(1000) - 502) < 3].max() > 0   # peak survives
    assert (out[:400] == 0).mean() > 0.5                      # most noise floor zeroed...
    assert out[:400].max() < 0.1 * out.max()                  # ...the rest crushed vs the peak
    # batched rows == independent per-row calls
    rows = np.stack([row, np.roll(row, 100)])
    batched = cen_filter(rows)
    assert np.allclose(batched[0], cen_filter(rows[0]), atol=1e-6)
    assert np.allclose(batched[1], cen_filter(rows[1]), atol=1e-6)


@pytest.mark.parametrize("up_chirp,sign", [(True, 1.0), (False, -1.0)])
def test_extract_doppler_shift_to_velocity(up_chirp, sign):
    # row1 = row0 shifted right by k px  ->  u = k * QUANTUM, sign per chirp
    k = 8
    width = 800
    row0 = _bumpy_row(width, [250, 400, 550])
    fft = np.stack([row0, np.roll(row0, k)])
    scan = extract_doppler(fft, [0.0, 0.0157], [1000, 1625], [up_chirp, not up_chirp],
                           range_window_px=(0, width))
    assert len(scan) == 1
    assert scan.velocity[0] == pytest.approx(sign * k * QUANTUM)
    assert scan.timestamp[0] == 1312   # (1000 + 1625) // 2
    assert scan.azimuth[0] == pytest.approx(0.00785)
    assert scan.azimuth_idx[0] == 0


def test_sector_rows_equal_fullscan_rows():
    # extraction on a row subset == the same pairs of the full scan (same range window)
    rng = np.random.default_rng(2)
    num_az, width = 12, 600
    rows = []
    for i in range(num_az):
        rows.append(np.roll(_bumpy_row(width, [200, 320, 440]), (i % 2) * 4)
                    + rng.random(width).astype(np.float32) * 0.05)
    fft = np.stack(rows)
    az = np.arange(num_az) * 0.0157
    ts = 1000 + np.arange(num_az, dtype=np.int64) * 625
    chirps = np.arange(num_az) % 2 == 0
    win = (0, width)
    full = extract_doppler(fft, az, ts, chirps, range_window_px=win)
    a, b = 4, 10
    sector = extract_doppler(fft[a:b], az[a:b], ts[a:b], chirps[a:b], range_window_px=win)
    keep = (full.azimuth_idx >= a) & (full.azimuth_idx < b - 1)
    assert np.array_equal(sector.velocity, full.velocity[keep])
    assert np.array_equal(sector.timestamp, full.timestamp[keep])
    assert np.array_equal(sector.azimuth_idx + a, full.azimuth_idx[keep])


def _scan(azimuths, velocities):
    n = len(azimuths)
    return DopplerScan(np.asarray(velocities, float), np.zeros(n, np.int64),
                       np.asarray(azimuths, float), np.arange(n))


NO_BIAS = replace(DEFAULT_CFG, x_bias_slope=0.0, x_bias_intercept=0.0,
                  y_bias_slope=0.0, y_bias_intercept=0.0)


def test_ransac_and_register_ego_full_sweep():
    rng = np.random.default_rng(3)
    az = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    vx, vy = 12.0, -2.5
    v = vx * np.cos(az) + vy * np.sin(az) + rng.normal(0, 0.1, az.size)
    outliers = rng.choice(az.size, 40, replace=False)
    v[outliers] += np.where(rng.random(40) > 0.5, 15.0, -15.0)
    scan = _scan(az, v)
    mask, model = ransac_scan(scan, NO_BIAS, model="ego", rng=np.random.default_rng(7))
    assert not mask[outliers].any()                     # movers/outliers excluded
    assert mask.sum() >= 250                            # static world kept
    est = register_scan(scan.take(mask), NO_BIAS, model="ego")
    assert np.allclose(est, [vx, vy], atol=0.05)


def test_register_ego_bias_correction():
    az = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    scan = _scan(az, 10.0 * np.cos(az) + 1.0 * np.sin(az))
    est = register_scan(scan, DEFAULT_CFG, model="ego")
    cfg = DEFAULT_CFG
    assert est[0] == pytest.approx(10.0 + 10.0 * cfg.x_bias_slope + cfg.x_bias_intercept, abs=1e-3)
    assert est[1] == pytest.approx(1.0 + 1.0 * cfg.y_bias_slope + cfg.y_bias_intercept, abs=1e-3)


def test_ransac_min_inliers_keeps_whole_scan():
    scan = _scan([0.0, 0.5, 1.0, 1.5], [1.0, 2.0, 3.0, 4.0])
    mask, model = ransac_scan(scan, model="ego")     # best consensus < default 10
    assert mask.all() and model is None


def test_sector_const_velocity():
    # narrow sector (~5 deg): constant radial velocity + outliers, 1-param model
    rng = np.random.default_rng(4)
    az = 1.2 + np.linspace(-0.045, 0.045, 14)
    alpha0 = 3.5
    v = alpha0 + rng.normal(0, 0.1, az.size)
    v[[2, 9]] = -10.0
    scan = _scan(az, v)
    mask, model = ransac_scan(scan, model="const", min_inliers=2)
    assert not mask[[2, 9]].any() and mask.sum() == 12
    est = register_scan(scan.take(mask), model="const")
    assert est[0] == pytest.approx(alpha0, abs=0.1)


def test_get_sector_velocity_end_to_end():
    # patch rows with a constant k-px pair shift -> alpha = k * QUANTUM;
    # chirp parity alternates so consecutive pairs agree in sign
    k, width, num_az = 6, 600, 10
    base = _bumpy_row(width, [200, 320, 440])
    fft = np.stack([np.roll(base, (i % 2) * k) for i in range(num_az)])
    az = 0.9 + np.arange(num_az) * 0.0157
    ts = 5000 + np.arange(num_az, dtype=np.int64) * 625
    chirps = np.arange(num_az) % 2 == 0
    alpha, scan, mask = get_sector_velocity(fft, az, ts, chirps, range_window_px=(0, width))
    assert len(scan) == num_az - 1 and mask.all()
    assert alpha == pytest.approx(k * QUANTUM, abs=1e-6)


def test_filter_scan_prefiltered_matches_direct():
    # filter-once-then-extract == the normal full-scan path, exactly
    img, _ = _synthetic_png(num_az=10, seed=5)
    ts, az, ch, fft = load_radar(img)
    cfg = replace(DEFAULT_CFG, max_range=13.0)
    filt, lo = filter_scan(fft, cfg)
    assert lo == int(cfg.min_range / cfg.radar_res)
    direct = extract_doppler(fft, az, ts, ch, cfg)
    pre = extract_doppler(filt, az, ts, ch, cfg, prefiltered=True)
    assert np.array_equal(pre.velocity, direct.velocity)
    assert np.array_equal(pre.azimuth_idx, direct.azimuth_idx)


def test_prefiltered_sector_crop():
    # sector cropped AFTER whole-scan filtering still recovers the synthetic shift
    k, width, num_az = 6, 600, 12
    base = _bumpy_row(width, [200, 320, 440])
    fft = np.stack([np.roll(base, (i % 2) * k) for i in range(num_az)])
    az = 0.9 + np.arange(num_az) * 0.0157
    ts = 5000 + np.arange(num_az, dtype=np.int64) * 625
    chirps = np.arange(num_az) % 2 == 0
    cfg = replace(DEFAULT_CFG, max_range=26.0)
    filt, lo = filter_scan(fft, cfg)
    a, b, s0, s1 = 3, 9, 150, 500          # rows 3..8, absolute range px 150..500
    patch = filt[a:b, s0 - lo:s1 - lo]
    alpha, scan, mask = get_sector_velocity(patch, az[a:b], ts[a:b], chirps[a:b],
                                            cfg, prefiltered=True)
    assert len(scan) == b - a - 1 and mask.all()
    assert alpha == pytest.approx(k * QUANTUM, abs=1e-6)


def test_write_doppler_csv(tmp_path):
    import cv2
    cfg = replace(DEFAULT_CFG, max_range=13.0)   # window fits the 300-bin synthetic rows
    radar_dir = tmp_path / "radar"
    radar_dir.mkdir()
    for f, ts0 in enumerate([1_700_000_000_000_000, 1_700_000_000_250_000]):
        img, _ = _synthetic_png(ts0=ts0, seed=f)
        cv2.imwrite(str(radar_dir / f"{ts0}.png"), img)
    out = tmp_path / "doppler_velocities.csv"
    rows = write_doppler_csv(radar_dir, out, cfg, progress_every=0)
    lines = out.read_text().strip().split("\n")
    assert lines[0] == "frame_timestamp,dopp_timestamp,dopp_azimuth,dopp_velocity,azimuth_idx"
    assert rows == len(lines) - 1 > 0
    first = lines[1].split(",")
    assert first[0] == "1700000000000000"
    assert abs(float(first[3])) <= DEFAULT_CFG.max_velocity
