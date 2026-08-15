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
