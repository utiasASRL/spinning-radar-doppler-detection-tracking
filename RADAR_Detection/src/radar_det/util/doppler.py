"""Doppler velocity + validity BEV channels for the radar detector.

The upstream pipeline estimates one radial velocity per *pair* of adjacent radar
azimuths via RANSAC — pairs (0,1),(1,2),...,(M-2,M-1) — dropping pairs whose fit
failed (they are simply absent from the CSV). This module turns that per-azimuth
signal into two extra input channels on the SAME Cartesian BEV grid as the power
image (pyboreas `radar_polar_to_cartesian`):

    velocity — radial doppler in m/s, 0 where invalid
    validity — 1 where the pair had a valid estimate, else 0

Two conventions worth noting:

  * The pair velocity for (i, i+1) belongs at the azimuth MIDPOINT. Verified
    against the raw scan: csv `dopp_azimuth[i]` == mean(raw_az[i], raw_az[i+1])
    to ~5e-5 rad (half a bin off either endpoint), so we render on the midpoint
    azimuth grid — half a bin from the power grid, which is where the
    measurement physically sits.

  * The wrap pair (M-1, 0) cannot be measured within one scan (azimuth 0 was
    swept a full rotation before azimuth M-1), so it is synthesised as the mean
    of THIS frame's (M-2, M-1) pair and the NEXT frame's (0, 1) pair, and is
    invalid if either is. This yields M values, matching the sensor's M azimuths.

Velocity is left in raw m/s here; divide by `VELOCITY_SCALE` at the dataset
boundary to bring it to ~[-1, 1] (observed hard sensor cap is +/-29.649 m/s).
"""
from __future__ import annotations
from typing import Optional, Tuple
import cv2
import numpy as np

from pyboreas.utils.radar import radar_polar_to_cartesian

VELOCITY_SCALE = 30.0  # m/s -> [-1, 1]; sensor Nyquist cap, applied downstream


def midpoint_azimuths(raw_azimuths: np.ndarray) -> np.ndarray:
    """Raw scan azimuths (M,) -> midpoint azimuth (M,) of each pair (i, i+1).

    Index i is the midpoint of raw pair (i, i+1); the last entry is the wrap pair
    (M-1, 0), continued past 2*pi so the vector stays monotonic for the warp.
    """
    az = np.asarray(raw_azimuths, dtype=np.float64).reshape(-1)
    mid = np.empty_like(az)
    mid[:-1] = 0.5 * (az[:-1] + az[1:])
    mid[-1] = 0.5 * (az[-1] + az[0] + 2.0 * np.pi)
    return mid


def pair0(azimuth_idx: np.ndarray, dopp_velocity: np.ndarray) -> Tuple[float, bool]:
    """(velocity, valid) of pair 0 for a frame — the piece the previous frame
    needs to synthesise its wrap pair. Missing/NaN -> (0.0, False)."""
    mask = np.asarray(azimuth_idx) == 0
    if not mask.any():
        return 0.0, False
    v = float(np.asarray(dopp_velocity, dtype=np.float32)[mask][0])
    return (0.0, False) if np.isnan(v) else (v, True)


def pair_velocity_validity(
    azimuth_idx: np.ndarray,
    dopp_velocity: np.ndarray,
    num_azimuths: int,
    next_pair0: Optional[Tuple[float, bool]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """One frame's CSV rows -> (velocity[M], validity[M]) in pair order.

    `azimuth_idx` / `dopp_velocity` are the frame's CSV columns (only the valid
    pairs 0..M-2 are present). `next_pair0` is `pair0(...)` of the following frame,
    used for the wrap pair M-1; pass None for the last frame of a clip (wrap
    pair then stays invalid).
    """
    velocity = np.zeros(num_azimuths, dtype=np.float32)
    validity = np.zeros(num_azimuths, dtype=np.float32)
    idx = np.asarray(azimuth_idx, dtype=int)
    vel = np.asarray(dopp_velocity, dtype=np.float32)
    good = ~np.isnan(vel)
    velocity[idx[good]] = vel[good]
    validity[idx[good]] = 1.0

    last = num_azimuths - 2  # this frame's final measured pair (M-2, M-1)
    if next_pair0 is not None:
        v_next, ok_next = next_pair0
        if validity[last] > 0 and ok_next:
            velocity[num_azimuths - 1] = 0.5 * (velocity[last] + v_next)
            validity[num_azimuths - 1] = 1.0
    return velocity, validity


def circular_run_lengths(flagged: np.ndarray) -> np.ndarray:
    """(n,) int: for each True entry, the length of its maximal contiguous True run,
    treating the array as circular; False entries get 0. (Ported verbatim from the
    validity study, _debug/scripts/doppler_neighbor_filter.py.)"""
    f = np.asarray(flagged, dtype=bool)
    n = f.size
    lengths = np.zeros(n, int)
    if not f.any():
        return lengths
    if f.all():
        lengths[:] = n
        return lengths
    s = int(np.argmin(f))                    # rotate so index 0 is False -> no run spans the seam
    g = np.roll(f, -s)
    d = np.diff(np.concatenate(([0], g.astype(np.int8), [0])))
    rotated = np.zeros(n, int)
    for st, en in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        rotated[st:en] = en - st
    return np.roll(rotated, s)


def filter_validity_runs(validity: np.ndarray, min_neighbors: int) -> np.ndarray:
    """Contiguous-NaN (local-validity) filter, the study's X: an invalid azimuth stays
    invalid only if it has >= min_neighbors contiguous invalid neighbours — i.e. its
    maximal circular invalid run has length >= min_neighbors+1. Shorter runs (isolated
    RANSAC dropouts, not movers) are reset to valid. min_neighbors=0 is the identity."""
    if min_neighbors <= 0:
        return validity
    val = np.asarray(validity, dtype=np.float32)
    flagged = val < 0.5
    revert = flagged & (circular_run_lengths(flagged) < min_neighbors + 1)
    out = val.copy()
    out[revert] = 1.0
    return out


def remove_ego(mid_azimuths: np.ndarray, velocity: np.ndarray, validity: np.ndarray,
               ego_vx: float, ego_vy: float) -> np.ndarray:
    """Subtract the ego-induced static range-rate from each VALID per-azimuth velocity.

    A static world point at azimuth th has measured radial velocity
    ``v_static(th) = ego_vx*cos th + ego_vy*sin th`` (radar-frame ego velocity, in the
    CSV's sign convention). Removing it leaves each ray's INDEPENDENT (object) radial
    motion; invalid rays stay 0. `ego_vx, ego_vy` come from `RadarClip.ego_velocity`
    (central finite-difference of the GT poses). Validated: the recovered ego matches
    the per-scan sinusoid fit in magnitude and direction (see _debug/scripts/gt_ego_removal.py).
    """
    v_static = ego_vx * np.cos(mid_azimuths) + ego_vy * np.sin(mid_azimuths)
    out = np.asarray(velocity, dtype=np.float32).copy()
    valid = np.asarray(validity) > 0.5
    out[valid] -= v_static[valid].astype(np.float32)
    return out


# ---- ego-motion Doppler removal on the polar POWER scan ---------------------
# An FMCW return is range-shifted by the RELATIVE radial velocity between sensor
# and target: delta_r = chirp_sign * beta * u (Boreas-RT chirps alternate up/down
# per azimuth, hence the zig-zag on fast returns). pyboreas Radar.remove_doppler
# undoes the EGO part of that shift with one mid-scan velocity; the functions
# below are the same correction generalised to a per-azimuth ego velocity (the
# ego can accelerate/turn during the ~250 ms scan), sampled from the GT applanix
# velocities of the neighbouring radar frames. Static world becomes exactly
# range-true; a mover keeps a residual shift of beta * (its own ground radial
# speed). The polar (and hence BEV) image SHAPE is unchanged — rows are shifted
# along range with edge replication — so projected GT boxes are unaffected.


def fit_ego_velocity(azimuths: np.ndarray, velocities: np.ndarray) -> np.ndarray:
    """One scan's per-pair doppler measurements -> sensor-frame ego velocity (2,).

    The spinning-radar-doppler ego model (doppler_extract.register_scan: IRLS Cauchy
    fit of v(az) = vx*cos + vy*sin + the hardware bias calibration), applied to the
    doppler CSV's (dopp_azimuth, dopp_velocity) rows — RANSAC inliers, so no re-RANSAC.
    Validated against applanix over all 144k zfull frames: median |err| 0.137 m/s
    (0.05 BEV px of range shift), and the fit IS v_se_in_s — the same convention the
    GT sidecar yields and `remove_doppler_shift` expects (no sign flip)."""
    from .doppler_extract import DopplerScan, register_scan
    az = np.asarray(azimuths, dtype=np.float64).ravel()
    vel = np.asarray(velocities, dtype=np.float64).ravel()
    good = np.isfinite(vel)
    scan = DopplerScan(vel[good], np.zeros(int(good.sum()), np.int64), az[good],
                       np.zeros(int(good.sum()), int))
    return register_scan(scan, model="ego")


def interp_ego_knots(times_us: np.ndarray, knot_ts_us: np.ndarray,
                     knot_v: np.ndarray) -> np.ndarray:
    """(M, 2) ego velocity at the query times: per-component lerp between per-scan
    knots, clamped outside. The estimated path's analogue of `sample_sensor_velocity`;
    lerping sensor-frame components ignores the inter-scan attitude change (~0.2% of
    speed in a hard 30 deg/s turn — below the estimator's 0.14 m/s noise floor)."""
    t = np.asarray(times_us, dtype=np.float64).ravel()
    kt = np.asarray(knot_ts_us, dtype=np.float64).ravel()
    kv = np.asarray(knot_v, dtype=np.float64).reshape(-1, 2)
    if len(kt) == 1:
        return np.repeat(kv, len(t), axis=0)
    return np.stack([np.interp(t, kt, kv[:, c]) for c in range(2)], axis=1)


def sample_sensor_velocity(times_us: np.ndarray, knot_ts_us: np.ndarray,
                           knot_v_world: np.ndarray, knot_R_world_sensor: np.ndarray) -> np.ndarray:
    """GT ego velocity in the SENSOR frame at each query time -> (M, 2) [vx, vy].

    Knots are per-radar-frame applanix GT: timestamps (micros), world (ENU)
    velocities (K, 3) and world->sensor rotations R_world_sensor (K, 3, 3).
    World velocity is lerped per component; the rotation is lerped through the
    relative rotation vector (as lidar_gt.transfer.PoseInterp), then
    v_sensor = R(t)^T v_world(t). Query times outside the knot span clamp to the
    boundary knot. The result is the pyboreas body_rate[:2] convention (v_se_in_s).
    """
    t = np.asarray(times_us, dtype=np.float64).ravel() * 1e-6
    kt = np.asarray(knot_ts_us, dtype=np.float64).ravel() * 1e-6
    v_world = np.asarray(knot_v_world, dtype=np.float64).reshape(len(kt), 3)
    rot = np.asarray(knot_R_world_sensor, dtype=np.float64).reshape(len(kt), 3, 3)
    if len(kt) < 2:
        v = rot[0].T @ v_world[0]
        return np.repeat(v[None, :2], len(t), axis=0)
    v = np.stack([np.interp(t, kt, v_world[:, c]) for c in range(3)], axis=1)
    i = np.clip(np.searchsorted(kt, t) - 1, 0, len(kt) - 2)
    a = np.clip((t - kt[i]) / (kt[i + 1] - kt[i]), 0.0, 1.0)
    out = np.empty((len(t), 2), dtype=np.float64)
    for j in np.unique(i):
        R0, R1 = rot[j], rot[j + 1]
        dphi = cv2.Rodrigues(R0.T @ R1)[0]
        for k in np.flatnonzero(i == j):
            R_t = R0 @ cv2.Rodrigues(a[k] * dphi)[0]
            out[k] = (R_t.T @ v[k])[:2]
    return out


def remove_doppler_shift(polar: np.ndarray, azimuths: np.ndarray, chirp_type: np.ndarray,
                         resolution: float, beta: float, velocity: np.ndarray) -> np.ndarray:
    """Doppler-correct a polar scan for ego motion; per-azimuth velocity variant of
    pyboreas Radar.remove_doppler (same row-wise warp, so the constant-velocity case
    is bit-identical to pyboreas).

    `velocity` is the ego ground velocity in the sensor frame — (M, 2) per azimuth
    (from `sample_sensor_velocity`) or one (2,) for the whole scan, in which case
    this matches pyboreas Radar.remove_doppler(beta, velocity=[vx, vy, ...]) exactly.
    Requires Boreas-RT scans (`chirp_type`). Returns a new array, same shape/dtype;
    cubic interpolation can overshoot, so power inputs should be re-clipped to [0, 1].
    """
    az = np.asarray(azimuths).ravel()
    vel = np.broadcast_to(np.asarray(velocity, dtype=np.float64).reshape(-1, 2), (len(az), 2))
    # pyboreas convention: radial velocity opposes the line-of-sight projection (v_es = -v_se)
    u = -vel[:, 0] * np.cos(az) - vel[:, 1] * np.sin(az)
    chirp_sign = np.where(np.asarray(chirp_type).ravel() == 0, -1.0, 1.0)
    shift = chirp_sign * beta * u / float(resolution)  # bins; SUBTRACTED from measured range
    height, width = polar.shape[:2]
    out = np.empty_like(polar)
    for idx in range(height):
        M_row = np.float32([[1, 0, -shift[idx]], [0, 1, 0]])
        out[idx] = cv2.warpAffine(polar[idx: idx + 1, :], M_row, (width, 1),
                                  flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out


def _corner_range_bins(radar_resolution, cart_resolution, cart_pixel_width) -> int:
    """# polar range bins so the scan circle reaches the square's corners."""
    if cart_pixel_width % 2 == 0:
        half = (cart_pixel_width / 2 - 0.5) * cart_resolution
    else:
        half = (cart_pixel_width // 2) * cart_resolution
    return int(np.ceil(half * np.sqrt(2.0) / radar_resolution)) + 1


def render_per_azimuth(
    azimuths: np.ndarray,
    values: np.ndarray,
    radar_resolution: float,
    cart_resolution: float,
    cart_pixel_width: int,
) -> np.ndarray:
    """Broadcast a per-azimuth scalar along range and warp to the Cartesian BEV.

    Enough range bins are used to reach the corners, so the circular scan fills
    the whole square; `radar_polar_to_cartesian`'s linear interpolation gives the
    azimuth-to-azimuth smoothing (and blends across zero-filled invalid rays).
    """
    n_range = _corner_range_bins(radar_resolution, cart_resolution, cart_pixel_width)
    polar = np.repeat(np.asarray(values, dtype=np.float32)[:, None], n_range, axis=1)
    az = np.asarray(azimuths, dtype=np.float32).reshape(-1, 1)
    cart = radar_polar_to_cartesian(az, polar, radar_resolution, cart_resolution, cart_pixel_width)
    return cart.astype(np.float32)


def doppler_bev(
    raw_azimuths: np.ndarray,
    radar_resolution: float,
    velocity: np.ndarray,
    validity: np.ndarray,
    cart_resolution: float,
    cart_pixel_width: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """(velocity, validity) pair vectors -> their Cartesian BEV maps, rendered on
    the midpoint azimuth grid so they align with the power image."""
    mid = midpoint_azimuths(raw_azimuths)
    vel = render_per_azimuth(mid, velocity, radar_resolution, cart_resolution, cart_pixel_width)
    val = render_per_azimuth(mid, validity, radar_resolution, cart_resolution, cart_pixel_width)
    return vel, val
