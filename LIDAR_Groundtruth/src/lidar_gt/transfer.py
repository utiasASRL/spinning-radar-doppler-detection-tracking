"""Stage 6 — transfer the ct_track labels from lidar time into each radar frame.

    CT_TRACK_<sequence>_mctrack_lidarframe.csv     (stage 5; lidar frames, 10 Hz)
      -> <sequence>_radar.csv                      (radar frames, 4 Hz, radar frame)
      -> labels_radar/<radar_frame>.txt            (same rows, one file per frame)

A radar image is not one instant: the beam sweeps 400 azimuths over ~250 ms, and
training uses the raw (motion-distorted) scans, so a correct label sits where the
object was WHEN THE BEAM SWEPT IT, not at the frame timestamp. Per track x frame:

  1. overlap [o1, o2] of the track's lifespan with the scan window [r1, r2]
     (r1/r2 = first/last per-azimuth timestamp; the frame id is the midpoint)
  2. box azimuth in the radar frame at o1 and at o2 (trajectory sampled at that
     instant, ego pose interpolated at that instant)
  3. the scan's azimuth->time clock maps those to t1, t2 — when the beam swept
     them; t = avg(t1, t2) is within ~1-4 ms of the true sweep moment (a box
     azimuth moves only a few of the 400 columns per scan). The seam needs no
     special case: a box path crossing 0/2pi puts t1, t2 at opposite scan ends
     and the average IS the scan midpoint — correct for a wrap-torn object.
  4. sample the trajectory at t, map world -> radar frame at pose(t), keep the
     box if its centroid lands inside the +-range_m BEV square.

Interpolation only (no tails): a box is emitted only when t falls inside the
track's observed span. Sole exception: the first/last radar scan can overhang
the lidar clip by up to ~180 ms (measured across routes), so a track alive at
the clip's first/last lidar frame may extrapolate across that boundary instead
of the frame losing its edge sector.

Conventions, mirroring the stage-5 CSV family:

  * input: TRUE lidar frame, yaw in pyboreas phi_ol (negated CCW heading) —
    the stage-5 schema minus ``cls``. Boxes are lifted to world with applanix
    lidar_poses.csv exactly as ct_track's own loader does, and trajectories are
    rebuilt knot-for-knot with ct_track's qcd, so ``Track.sample`` reproduces
    the fitted continuous-time trajectory (ct_track's loader itself rejects the
    cls-less header, hence the small parser here).
  * output: RADAR frame at the box's own sweep time t; yaw keeps the boreas
    sign convention (negated CCW heading in the radar axes). vx,vy are the
    track velocity at t rotated into the radar frame (ground-referenced, like
    the lidar CSV: a parked car reads ~0). A labelled frame with no boxes keeps
    a track_id=-1 marker row (and an empty txt file) so it still trains as a
    true negative.

The radar BEV square and the rotated-lidar detection square are the SAME
+-75.2 m region by construction (rotate_deg 42.5 = atan(0.675/0.738), coaxial
sensors), so the final crop only removes boxes the re-timing itself moved out.

CLI:  python -m lidar_gt.cli transfer --config <yaml> [--sequence <name>]
"""
from __future__ import annotations
import csv
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import yaml
from pylgmath import so3op
from pyboreas import BoreasDataset

from ct_track.data_types import Box, TrackSet
from ct_track.loaders.mctrack import load_sensor_poses

RADAR_COLS = ["track_id", "x", "y", "z", "l", "w", "h", "yaw", "score", "vx", "vy"]
HEADER = ["frame"] + RADAR_COLS

# A track starting/ending within this of the clip's first/last lidar frame counts
# as alive at the clip edge and may extrapolate across it (see module docstring).
EDGE_SLACK = 0.15  # s

_TS_MAX = 9_999_999_999_999_999


# ---- inputs -----------------------------------------------------------------
def load_qcd(ct_track_root: str) -> np.ndarray:
    """ct_track's constant-velocity process noise — the one non-CSV parameter the
    trajectory rebuild needs (it shapes interpolation between knots, not the knots)."""
    p = Path(ct_track_root) / "src" / "ct_track" / "config" / "optimization.yaml"
    return np.asarray(yaml.safe_load(p.read_text())["qcd"], dtype=float)


def load_tracks(csv_path: str, poses_csv: str, qcd: np.ndarray) -> TrackSet:
    """CT_TRACK csv (lidar frame, phi_ol yaw, no cls) -> TrackSet with trajectories.

    Mirrors MCTrackLoader._make_box / write_boxes exactly, minus the measurement
    hygiene (score floor, small-velocity zeroing): the CSV holds ct_track's own
    OUTPUT — every box already cleared its thresholds and the stored pose/velocity
    ARE the solved knot states, so they are reconstructed verbatim.
    """
    poses = load_sensor_poses(poses_csv)
    tracks = TrackSet()
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in HEADER if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{csv_path}: missing columns {missing} (header {reader.fieldnames})")
        for row in reader:
            ts_us = int(row["frame"])
            T_s_b = np.eye(4)
            # CSV yaw is phi_ol = -(CCW heading); negate back, as ct_track's loader does
            T_s_b[:3, :3] = so3op.vec2rot(np.array([0.0, 0.0, -float(row["yaw"])]).reshape(3, 1))
            T_s_b[:3, 3] = [float(row["x"]), float(row["y"]), float(row["z"])]
            v_body = T_s_b[:2, :2].T @ np.array([float(row["vx"]), float(row["vy"])])
            tracks.add_box(str(int(row["track_id"])), Box(
                timestamp=ts_us * 1e-6,
                pose=poses[ts_us] @ T_s_b,
                velocity=np.array([v_body[0], v_body[1], 0.0, 0.0, 0.0, 0.0]),
                lwh=(float(row["l"]), float(row["w"]), float(row["h"])),
                score=float(row["score"]),
            ))
    for track in tracks.tracks.values():
        track.rebuild_trajectory(qcd)
    return tracks


class PoseInterp:
    """T_world_radar(t): the 10 Hz lidar poses composed with the static
    lidar->radar extrinsic, piecewise-linearly interpolated (translation lerp,
    rotation via the relative rotation vector). Beyond the first/last knot the
    boundary interval extends linearly — the clip-edge overhang (<= ~180 ms)."""

    def __init__(self, poses_by_us: Dict[int, np.ndarray], T_lidar_radar: np.ndarray):
        ts = np.array(sorted(poses_by_us), dtype=np.int64)
        self._t = ts * 1e-6
        self._T = np.stack([poses_by_us[t] @ T_lidar_radar for t in ts])

    def __call__(self, t: float) -> np.ndarray:
        i = int(np.clip(np.searchsorted(self._t, t) - 1, 0, len(self._t) - 2))
        a = (t - self._t[i]) / (self._t[i + 1] - self._t[i])  # unclamped -> extrapolates
        T0, T1 = self._T[i], self._T[i + 1]
        out = np.eye(4)
        out[:3, 3] = (1.0 - a) * T0[:3, 3] + a * T1[:3, 3]
        dphi = so3op.rot2vec(np.ascontiguousarray(T0[:3, :3].T @ T1[:3, :3]))
        out[:3, :3] = T0[:3, :3] @ so3op.vec2rot(a * dphi)
        return out


class AzimuthClock:
    """One radar scan's azimuth -> time mapping (400 monotonic azimuths, ~250 ms)."""

    def __init__(self, azimuths: np.ndarray, times_us: np.ndarray):
        self._az = np.asarray(azimuths, dtype=float).ravel()
        self._ts = np.asarray(times_us, dtype=float).ravel() * 1e-6
        if not np.all(np.diff(self._az) > 0):
            raise ValueError("radar azimuths not strictly increasing — corrupt scan?")
        self.r1, self.r2 = float(self._ts[0]), float(self._ts[-1])

    def t(self, theta: float) -> float:
        """Sweep time of azimuth theta (rad, [0, 2pi)). The ~0.9 deg wrap sector
        between the last and first azimuth clamps to the nearer end (<= 0.7 ms)."""
        return float(np.interp(theta, self._az, self._ts))


# ---- the per-frame transfer -------------------------------------------------
def new_stats() -> dict:
    return {"no_tails": 0, "cropped": 0, "edge_extrapolated": 0, "dt_mid": []}


def _azimuth(track, t: float, pose_interp: PoseInterp) -> float:
    """Box azimuth in the radar frame at instant t (trajectory and ego pose both
    evaluated at t). atan2(y, x) mod 2pi matches pyboreas' azimuth convention
    (radar_polar_to_cartesian places azimuth a at cartesian angle atan2(y, x))."""
    p_w = np.append(track.sample(t).pose[:3, 3], 1.0)
    p_r = np.linalg.inv(pose_interp(t)) @ p_w
    return float(np.arctan2(p_r[1], p_r[0]) % (2.0 * np.pi))


def transfer_frame(clock: AzimuthClock, tracks: TrackSet, pose_interp: PoseInterp,
                   clip_lo: float, clip_hi: float, range_m: float,
                   n_queries: int, stats: dict) -> List[tuple]:
    """One radar frame -> its label rows (RADAR_COLS order, minus the frame id).

    Candidates come from ``n_queries`` evenly spaced ``subset_at_time`` calls over
    the scan window: spacing <= one lidar period provably catches every track with
    >= 2 boxes (a 1-box track has a zero-length span and could only contribute if
    t hit its lone timestamp exactly, so missing those is a no-op)."""
    ids = set()
    for q in np.linspace(clock.r1, clock.r2, n_queries):
        ids.update(tracks.subset_at_time(float(q)).tracks)

    rows = []
    for tid in sorted(ids, key=int):
        track = tracks.tracks[tid]
        lo, hi = track.start_timestamp, track.end_timestamp
        o1, o2 = max(clock.r1, lo), min(clock.r2, hi)
        if o1 > o2:
            continue
        t = 0.5 * (clock.t(_azimuth(track, o1, pose_interp)) +
                   clock.t(_azimuth(track, o2, pose_interp)))
        t_lo = min(lo, clock.r1) if lo - clip_lo <= EDGE_SLACK else lo
        t_hi = max(hi, clock.r2) if clip_hi - hi <= EDGE_SLACK else hi
        if not t_lo <= t <= t_hi:
            stats["no_tails"] += 1
            continue
        if not lo <= t <= hi:
            stats["edge_extrapolated"] += 1

        box = track.sample(t)
        T_r_b = np.linalg.inv(pose_interp(t)) @ box.pose
        x, y, z = T_r_b[:3, 3]
        if max(abs(x), abs(y)) > range_m:
            stats["cropped"] += 1
            continue
        # heading as a direction through the full rotation (the lidar->radar
        # extrinsic contains a z-flip, so the composed R_r_b is not a pure z
        # rotation); boreas sign convention = negated CCW angle
        yaw = -float(np.arctan2(T_r_b[1, 0], T_r_b[0, 0]))
        v_r = T_r_b[:3, :3] @ np.asarray(box.velocity, dtype=float).reshape(-1)[:3]
        stats["dt_mid"].append(t - 0.5 * (clock.r1 + clock.r2))
        rows.append((int(tid), float(x), float(y), float(z), *box.lwh, yaw,
                     float(box.score), float(v_r[0]), float(v_r[1])))
    return rows


# ---- outputs ----------------------------------------------------------------
def write_radar_csv(path: str, frames: Iterable[Tuple[str, list]]) -> int:
    """``frames``: (radar_frame_id, rows) pairs. A labelled frame with no boxes
    contributes no rows — its empty file in the label folder is the record that it
    was labelled and genuinely empty. (It used to get a ``track_id=-1`` marker row
    here, but -1 is not a track, and consumers that miss the convention ingest a
    phantom zero-size box at the origin.) The return counts labelled frames,
    empties included, so it still matches the label-folder file count.
    Floats are repr()-formatted (lossless round trip, like the stage-5 CSVs)."""
    n = 0
    with open(path, "w") as f:
        f.write(",".join(HEADER) + "\n")
        for frame_id, rows in frames:
            n += 1
            for r in rows:
                f.write(",".join([str(frame_id), str(int(r[0]))] +
                                 [repr(float(v)) for v in r[1:]]) + "\n")
    return n


def write_labels(txt_dir: str, frames: Iterable[Tuple[str, list]]) -> str:
    """One ``<radar_frame>.txt`` per labelled frame, rows minus the frame column
    (space-separated, Boreas label-folder style); no boxes -> empty file, which is
    the only record that such a frame was labelled at all — the CSV omits it."""
    out = Path(txt_dir)
    out.mkdir(parents=True, exist_ok=True)
    for frame_id, rows in frames:
        with open(out / f"{frame_id}.txt", "w") as f:
            for r in rows:
                f.write(" ".join([str(int(r[0]))] + [repr(float(v)) for v in r[1:]]) + "\n")
    return str(out)


# ---- the stage --------------------------------------------------------------
def input_csv(cfg) -> Path:
    """The CT_TRACK csv this stage consumes (explicit override or stage 5's output)."""
    if cfg.transfer.csv:
        return Path(cfg.transfer.csv)
    seq = cfg.data.sequence
    return (Path(cfg.export.dir) / "ct_track" / f"{seq}_mctrack_lidarframe"
            / f"CT_TRACK_{seq}_mctrack_lidarframe.csv")


def run_transfer(cfg) -> dict:
    seq = cfg.data.sequence
    out_dir = Path(cfg.transfer.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src = input_csv(cfg)
    if not src.exists():
        raise FileNotFoundError(f"{src} missing — run `ct_track` first")
    poses_csv = Path(cfg.data.root) / seq / "applanix" / "lidar_poses.csv"

    tracks = load_tracks(str(src), str(poses_csv), load_qcd(cfg.export.ct_track_root))
    n_boxes_in = sum(len(t) for t in tracks.tracks.values())
    print(f"[transfer] {src.name}: {len(tracks)} tracks / {n_boxes_in} boxes", flush=True)

    boreas = BoreasDataset(cfg.data.root, split=[[seq, 0, _TS_MAX]], verbose=False)
    s = boreas.sequences[0]
    if not s.radar_frames:
        raise FileNotFoundError(f"{seq}: no radar frames under {cfg.data.root}")
    T_lidar_radar = np.linalg.inv(np.asarray(s.calib.T_radar_lidar, dtype=float))
    pose_interp = PoseInterp(load_sensor_poses(str(poses_csv)), T_lidar_radar)

    # sanity: the interpolant against applanix's own radar poses at every scan
    # midpoint (frame 0's midpoint can precede the first lidar pose — that point
    # exercises the extrapolation branch the clip edge relies on)
    errs = np.array([np.linalg.norm(pose_interp(f.timestamp_micro * 1e-6)[:3, 3]
                                    - np.asarray(f.pose, dtype=float)[:3, 3])
                     for f in s.radar_frames])
    print(f"[transfer] pose check vs radar_poses.csv: mean {errs.mean() * 100:.1f} cm, "
          f"max {errs.max() * 100:.1f} cm over {len(errs)} frames", flush=True)
    if errs.max() > 0.5:
        print("[transfer] WARNING: pose interpolant disagrees with radar poses by "
              ">0.5 m — check calib/applanix consistency for this route", flush=True)

    lidar_ts = [f.timestamp_micro * 1e-6 for f in s.lidar_frames]
    clip_lo, clip_hi = min(lidar_ts), max(lidar_ts)

    stats = new_stats()
    per_frame: List[Tuple[str, list]] = []
    skipped = 0
    for i, f in enumerate(s.radar_frames):
        f.load_data()
        clock = AzimuthClock(f.azimuths, f.timestamps)
        f.unload_data()
        if clock.r2 <= clip_lo or clock.r1 >= clip_hi:   # scan entirely outside the clip
            skipped += 1
            continue
        rows = transfer_frame(clock, tracks, pose_interp, clip_lo, clip_hi,
                              cfg.transfer.range_m, cfg.transfer.n_queries, stats)
        per_frame.append((str(int(f.timestamp_micro)), rows))
        if (i + 1) % 200 == 0:
            print(f"[transfer] {i + 1}/{len(s.radar_frames)} frames, "
                  f"{sum(len(r) for _, r in per_frame)} boxes", flush=True)

    csv_path = out_dir / f"{seq}_radar.csv"
    n_frames = write_radar_csv(str(csv_path), per_frame)
    labels = write_labels(str(out_dir / "labels_radar"), per_frame)

    n_out = sum(len(r) for _, r in per_frame)
    n_empty = sum(1 for _, r in per_frame if not r)
    dt = np.abs(np.array(stats["dt_mid"])) * 1e3 if stats["dt_mid"] else np.zeros(1)
    print(f"[transfer] {n_frames} radar frames ({n_empty} empty, {skipped} outside clip) "
          f"-> {n_out} boxes | dropped: {stats['no_tails']} no-tails, "
          f"{stats['cropped']} out-of-square | {stats['edge_extrapolated']} clip-edge "
          f"extrapolated | |t - frame mid|: mean {dt.mean():.1f} ms, max {dt.max():.1f} ms",
          flush=True)
    video = render_video(cfg, str(csv_path), str(src)) if cfg.transfer.video else None
    return {"csv": str(csv_path), "labels": labels, "frames": n_frames,
            "boxes": n_out, "video": video}


def render_video(cfg, radar_csv: str, src_csv: str) -> str:
    """Side-by-side lidar|radar check video over a few sampled windows — driven as a
    black box through radar_det's `transfer_video` CLI in the `radar` env (this stage
    runs in the ms3d env, which has no radar_det/torch stack)."""
    import subprocess
    seg = cfg.transfer.video_segments
    cmd = [cfg.transfer.video_python, "-m", "radar_det.cli", "transfer_video",
           "--root", cfg.data.root, "--seq", cfg.data.sequence,
           "--csv", radar_csv, "--src-csv", src_csv, "--out", cfg.transfer.video,
           "--range-m", str(cfg.transfer.range_m),
           "--segments", *(str(s) for s in seg),
           "--segment-frames", str(cfg.transfer.video_segment_frames)]
    print(f"[transfer] rendering check video -> {cfg.transfer.video}", flush=True)
    subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)
    return cfg.transfer.video
