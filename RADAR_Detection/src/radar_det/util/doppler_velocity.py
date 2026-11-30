"""Per-vehicle longitudinal velocity from the radar Doppler zig-zag.

Productionised from the `_debug/doppler_gt_alignment` study. The operating point is the
one that study recommended and is NOT free to drift, because every constant here was
chosen against measured error: fill election, thr 3 m/s, majority rule, 75 deg view
gate, inverse-variance projection. On GT sectors it reached 81.7% coverage at MAE
1.39 m/s per vehicle (vs the [0,0] prior, whose error IS the vehicle's speed).

How it works, per detected box, in one scan:

  1. sector      the box is bloated by `buffer_m` and mapped to (azimuth, range) bounds
  2. candidates  for each ADJACENT azimuth pair inside the sector, the radial velocity
                 is read off the chirp zig-zag: consecutive rows alternate chirp slope,
                 so a moving target's range shifts between them by beta*u. Top-3 NCC
                 peaks are kept, sub-pixel refined -> up to 3 hypotheses per pair.
  3. residual    a static template (elementwise MIN of the two per-chirp-parity medians)
                 is subtracted and the same extraction is run on the residual, giving 3
                 more hypotheses that survive where the car is buried in static clutter.
                 MIN not median: within one parity the car sits at ONE range, so each
                 parity median contains the car only at its own position; their min is
                 car-free.
  4. election    the hypothesis best supported across azimuths wins, each azimuth then
                 takes its closest candidate within `thr`
  5. gate        azimuths more than 75 deg off the vehicle's heading carry almost no
                 longitudinal information (cos -> 0), so they are dropped
  6. projection  radial components are least-squares projected onto the heading

Returns NaN when the vehicle cannot be estimated (too few azimuths, election lacks a
majority, or every azimuth fails the view gate). Callers MUST treat NaN as "no
information" and fall back, never as zero velocity.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .doppler_extract import DEFAULT_CFG, cen_filter, filter_scan

# u_meas sign vs GT ground velocity: u = SIGN * (vx cos th + vy sin th). Measured on
# skyway movers: SIGN=-1 gives MAE 2.47 / corr +0.71, SIGN=+1 gives 17.97 / -0.71.
SIGN = -1.0

# pad 130 px, peaks accepted only within |shift| <= 100 px: keeps +-43.6 m/s usable
# while excluding the boundary region where the template mostly overlaps zero padding.
CFG = replace(DEFAULT_CFG, max_velocity=45.0, pad_num=130)
GUARD_PX, TOP_K = 100, 3

SCORE_GATE = 0.75      # keep candidates scoring >= 75% of the azimuth's best
THR = 3.0              # m/s, election support radius
GATE_DEG = 75.0        # drop azimuths this far off heading
BUFFER_M = 1.0         # sector bloat ("b1" in the study)
_CMIN = np.cos(np.radians(GATE_DEG))


def box_sector(x, y, l, w, yaw_ccw, buf=BUFFER_M):
    """Box -> bloated sector (az_lo, az_hi [rad, may exceed 2pi], r_lo, r_hi [m])."""
    az_b, r_b = (buf, buf) if np.isscalar(buf) else buf
    ca, sa = np.cos(yaw_ccw), np.sin(yaw_ccw)
    dx = np.array([ca, sa]) * l / 2.0
    dy = np.array([-sa, ca]) * w / 2.0
    corners = np.array([[x, y] + sx * dx + sy * dy for sx in (-1, 1) for sy in (-1, 1)])
    r = np.hypot(corners[:, 0], corners[:, 1])
    az_c = np.arctan2(y, x)
    az = np.arctan2(corners[:, 1], corners[:, 0])
    az += 2 * np.pi * np.round((az_c - az) / (2 * np.pi))     # unwrap around centre ray
    r_c = max(np.hypot(x, y), 1e-3)
    return (az.min() - az_b / r_c, az.max() + az_b / r_c,
            max(r.min() - r_b, 0.0), r.max() + r_b)


def sector_row_blocks(az_grid, az_lo, az_hi):
    """Scan rows inside [az_lo, az_hi] -> contiguous (a, b) ranges, b exclusive.

    Blocks never bridge the scan seam: rows M-1 and 0 are a full rotation apart in
    time, so pairing them would read a 0.25 s displacement as an adjacent-pair shift.
    """
    span = az_hi - az_lo
    if span >= 2 * np.pi:
        return [(0, len(az_grid))]
    mask = np.mod(az_grid - az_lo, 2 * np.pi) <= span
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    splits = np.flatnonzero(np.diff(idx) > 1)
    return [(int(b[0]), int(b[-1]) + 1) for b in np.split(idx, splits + 1)]


def pair_candidates(row_a, row_b, up_chirp, cfg=CFG, k=TOP_K, guard_px=GUARD_PX):
    """Top-k local NCC maxima for one azimuth pair -> [(velocity, score), ...]."""
    import cv2
    pad = cfg.pad_num
    width = row_a.shape[0]
    padded = np.zeros((1, width + 2 * pad), dtype=np.float32)
    padded[0, pad:pad + width] = row_b
    c = cv2.matchTemplate(padded, row_a.reshape(1, -1), cv2.TM_CCORR_NORMED).ravel()
    loc = np.flatnonzero((c[1:-1] > c[:-2]) & (c[1:-1] >= c[2:])) + 1
    loc = loc[np.abs(loc - pad) <= guard_px]
    if loc.size == 0:
        return []
    top = loc[np.argsort(c[loc])[::-1][:k]]
    beta_s = cfg.beta if up_chirp else -cfg.beta
    out = []
    for i0 in top:
        denom = c[i0 - 1] - 2 * c[i0] + c[i0 + 1]
        delta = 0.5 * (c[i0 - 1] - c[i0 + 1]) / denom if denom < 0 else 0.0
        out.append((float((i0 + delta - pad) / 2.0 * cfg.radar_res / beta_s), float(c[i0])))
    return out


def _gate(U, S):
    """NaN out candidates scoring below SCORE_GATE of their azimuth's best."""
    return np.where(S >= SCORE_GATE * S[:, :1], U, np.nan)


def elect(U_pool, primaries, thr=THR):
    """-> (per-azimuth chosen value, votes). The hypothesis with the most primary
    support wins; each azimuth then takes its nearest pool candidate within `thr`."""
    cands = U_pool[np.isfinite(U_pool)]
    if cands.size == 0:
        return np.full(U_pool.shape[0], np.nan), 0
    prim = np.stack(primaries, axis=1)
    dp = np.abs(prim[None, :, :] - cands[:, None, None])
    support = (np.nanmin(dp, axis=2) < thr).sum(axis=1)
    alpha = cands[int(support.argmax())]
    db = np.abs(U_pool - alpha)
    db[~np.isfinite(db)] = np.inf
    kb = db.argmin(axis=1)
    ok = db[np.arange(U_pool.shape[0]), kb] < thr
    chosen = np.where(ok, U_pool[np.arange(U_pool.shape[0]), kb], np.nan)
    votes = int((np.nanmin(np.abs(prim - alpha), axis=1) < thr).sum())
    return chosen, votes


def project(chosen, theta, yaw_ccw, cmin=None):
    """Per-azimuth radial -> one longitudinal speed, or NaN if the view gate empties it.

    `cmin` overrides the default |cos(theta - yaw)| gate. Raising it (a TIGHTER angular
    gate) drops near-broadside azimuths, whose small cos would otherwise leave the
    least-squares denominator sum(c^2) tiny and amplify noise into huge speeds; lowering
    it keeps more azimuths, so fewer vehicles go unestimated. That is the trade this
    parameter exists to sweep."""
    cmin = _CMIN if cmin is None else cmin
    cosd = np.cos(theta - yaw_ccw)
    keep = np.isfinite(chosen) & (np.abs(cosd) >= cmin)
    if not keep.any():
        return np.nan
    uu, cc = chosen[keep], cosd[keep]
    return float(SIGN * np.sum(uu * cc) / np.sum(cc ** 2))


class DopplerVelocity:
    """Per-sequence estimator: one ego-Doppler-removed scan in, longitudinal speeds out.

    Holds a RadarClip with `remove_doppler=True` because the extraction reads the
    zig-zag of MOVING targets; leaving the ego shift in swamps it with the ego's own
    range walk.
    """

    def __init__(self, root: str, seq: str, buffer_m: float = BUFFER_M, cfg=CFG,
                 ego_source: str = "gt"):
        from ..data.bev import BevGrid
        from ..data.radar import RadarClip
        # size=64 is deliberate: the BEV warp is never used here, only the polar scan,
        # and a full-size grid would cost memory for nothing.
        self.clip = RadarClip(root, seq, BevGrid(range_m=75.2, size=64),
                              remove_doppler=True, remove_doppler_velocity=ego_source)
        self.buffer_m, self.cfg = buffer_m, cfg

    def polar(self, frame_id: str):
        """-> (polar [0,1], azimuths, timestamps, chirp parity) with ego Doppler removed."""
        from .doppler import remove_doppler_shift, sample_sensor_velocity
        clip = self.clip
        frame = clip._frame(str(frame_id))
        frame.load_data()
        frame.remove_offset(clip._radar_offset)
        np.clip(frame.polar, 0.0, 1.0, out=frame.polar)
        if clip.remove_doppler_velocity == "doppler":
            vel = clip._est_velocity(frame)
        else:
            vel = sample_sensor_velocity(frame.timestamps, *clip._velocity_knots())
        polar = remove_doppler_shift(frame.polar, frame.azimuths, frame.chirp_type,
                                     frame.resolution, clip._doppler_beta, vel)
        np.clip(polar, 0.0, 1.0, out=polar)
        az = np.asarray(frame.azimuths, dtype=np.float64).ravel()
        ts = np.asarray(frame.timestamps, dtype=np.int64).ravel()
        chirps = np.asarray(frame.chirp_type).ravel().astype(bool)
        frame.polar = None
        return polar.astype(np.float32), az, ts, chirps

    def frame_context(self, frame_id: str):
        polar, az_grid, ts, chirps = self.polar(frame_id)
        filt, lo_px = filter_scan(polar, self.cfg)
        raw_win = polar[:, lo_px:lo_px + filt.shape[1]]
        return filt, lo_px, az_grid, chirps, raw_win

    def estimate_frame(self, frame_id: str, boxes: np.ndarray, cmins=None) -> np.ndarray:
        """boxes: (N, 7) [x, y, z, l, w, h, yaw_ccw] in the RADAR frame.
        -> (N,) longitudinal speed along each box's heading, NaN where unestimable.
        With `cmins` (a list of gate values) -> (len(cmins), N): the SAME per-azimuth
        measurements projected through each gate, so a gate sweep costs one pass."""
        if len(boxes) == 0:
            return np.zeros(0) if cmins is None else np.zeros((len(cmins), 0))
        return self.estimate_with_context(self.frame_context(frame_id), boxes, cmins)

    def estimate_with_context(self, ctx, boxes: np.ndarray, cmins=None) -> np.ndarray:
        filt, lo_px, az_grid, chirps, raw_win = ctx
        res = self.cfg.radar_res
        nonzero = (filt != 0).any(axis=1)
        out = (np.full(len(boxes), np.nan) if cmins is None
               else np.full((len(cmins), len(boxes)), np.nan))

        for bi, b in enumerate(boxes):
            x, y, l, w, yaw = b[0], b[1], b[3], b[4], b[6]
            az_lo, az_hi, r_lo, r_hi = box_sector(x, y, l, w, yaw, self.buffer_m)
            s0 = max(int(r_lo / res) - lo_px, 0)
            s1 = min(int(np.ceil(r_hi / res)) - lo_px, filt.shape[1])
            if s1 - s0 < 4:
                continue

            thetas, U = [], []
            for a, bb in sector_row_blocks(az_grid, az_lo, az_hi):
                resid = None
                if bb - a >= 4 and s1 - s0 >= 60:      # room for a template + Cen kernel
                    raw = raw_win[a:bb, s0:s1]
                    par = chirps[a:bb]
                    if par.sum() >= 2 and (~par).sum() >= 2:
                        template = np.minimum(np.median(raw[par], axis=0),
                                              np.median(raw[~par], axis=0))
                        resid = cen_filter(np.clip(raw - template, 0.0, None),
                                           self.cfg.sigma_gauss, self.cfg.z_q)
                for i in range(a, bb - 1):
                    rawc, rrc = [], []
                    if nonzero[i] and nonzero[i + 1]:
                        rawc = pair_candidates(filt[i, s0:s1], filt[i + 1, s0:s1],
                                               bool(chirps[i]), self.cfg)
                        if resid is not None:
                            r0, r1 = resid[i - a], resid[i - a + 1]
                            if r0.any() and r1.any():
                                rrc = pair_candidates(r0, r1, bool(chirps[i]), self.cfg)
                    if not rawc:
                        continue                        # no primary -> azimuth unusable
                    ur = [np.nan] * 3; sr = [np.nan] * 3
                    us = [np.nan] * 3; ss = [np.nan] * 3
                    for k, (u, s) in enumerate(rawc[:3]):
                        ur[k], sr[k] = u, s
                    for k, (u, s) in enumerate(rrc[:3]):
                        us[k], ss[k] = u, s
                    thetas.append((az_grid[i] + az_grid[i + 1]) / 2.0)
                    U.append((ur, sr, us, ss))

            if not U:
                continue
            Ur = _gate(np.array([r[0] for r in U], float), np.array([r[1] for r in U], float))
            Us = _gate(np.array([r[2] for r in U], float), np.array([r[3] for r in U], float))
            n_meas = int(np.isfinite(Ur[:, 0]).sum())
            if n_meas == 0:
                continue
            chosen, votes = elect(np.concatenate([Ur, Us], axis=1), [Ur[:, 0]], THR)
            if votes < max(2, 0.5 * n_meas):           # majority rule
                continue
            th = np.asarray(thetas)
            if cmins is None:
                out[bi] = project(chosen, th, yaw)
            else:
                for ci_, cm in enumerate(cmins):
                    out[ci_, bi] = project(chosen, th, yaw, cmin=cm)
        return out


DEADBAND_MS = 2.0


def longitudinal_to_radar_xy(v_long: np.ndarray, yaw_ccw: np.ndarray,
                             deadband: float = DEADBAND_MS) -> np.ndarray:
    """Longitudinal speed -> [vx, vy] in the RADAR frame.

    Assumes zero lateral velocity, which is what the non-holonomic constraint gives for
    a road vehicle: it travels along its own heading. NaN (unestimable) becomes [0, 0],
    matching the lidar MS3D->MCTrack stage's prior exactly.

    `deadband` snaps small speeds to EXACTLY zero. A parked car does not read as 0.00 --
    it reads as ~1 m/s of estimator noise, and asserting that a stationary vehicle is
    drifting is worse than asserting nothing. Measured on skyway (150 frames, 3107
    matched boxes) the deadband is close to free:

        deadband   total MAE   static MAE   fast MAE
          0.0        1.255       0.914        3.702
          2.0        0.902       0.504        3.707      <- default
          4.0        0.719       0.294        3.726
        [0,0] only   1.606       0.071       12.717

    Total MAE keeps falling past 4.0 because these routes are ~86% parked, so the sweep
    has no interior optimum to find. 2.0 is therefore a judgement, not an argmin: it is
    ~2x the estimator's own static-case error (so it zeroes what is indistinguishable
    from noise) while staying below the study's 3 m/s "moving" boundary (so genuinely
    slow vehicles keep their estimate). Raising it trades real slow motion for tidier
    statics.
    """
    v = np.where(np.isfinite(v_long), v_long, 0.0)
    v = np.where(np.abs(v) < deadband, 0.0, v)
    return np.stack([v * np.cos(yaw_ccw), v * np.sin(yaw_ccw)], axis=1)
