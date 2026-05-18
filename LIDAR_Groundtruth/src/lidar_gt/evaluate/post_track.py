"""Post-hoc SimpleTrack-style tracker.

Decorates a stream of per-frame detections with stable track IDs so that
models without a built-in tracker (raw CenterPoint, PointPillars, etc.) can
still be scored against the tracking metrics.

Algorithm — class-conditioned, runs separately per class:
  - State per track: (x, y, vx, vy) in WORLD frame, evolved by a constant-velocity
    Kalman filter. Time-step dt is computed from consecutive frame timestamps
    (microsecond resolution from the frame_id string).
  - Association each frame: compute centre distance in world frame between
    predicted track positions and current detections. Hungarian assignment with
    a hard distance threshold.
  - Matched detections inherit the matched track's ID. Unmatched detections
    with score >= min_birth_score birth new tracks (with their own ID).
  - Tracks die after `max_age` consecutive un-matched frames.
  - We DO NOT extrapolate predicted boxes into output frames — the tracker
    only stamps existing detections with stable IDs. (No KF-only ghost frames.)

Coordinate frames:
  - Detections arrive in lidar frame. We transform centres to world using
    T_world_lidar(frame_id) from applanix/lidar_poses.csv.
  - Output boxes stay in lidar frame — we only set track_ids, never touch geometry.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------------------
# Pose loading: handles both GPSTime (working slice) and ROSTime (objects-v1)
# column names found on Boreas.
# ---------------------------------------------------------------------------

def _euler_zyx_to_R(roll: float, pitch: float, heading: float) -> np.ndarray:
    """NED heading -> ENU yaw rotation matrix. Matches datasets/boreas.py."""
    yaw = np.pi / 2 - heading
    cr, sr = np.cos(roll), np.sin(-roll)
    cp, sp = np.cos(pitch), np.sin(-pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def load_lidar_poses(gt_root: str | Path) -> Dict[str, np.ndarray]:
    """Read applanix/lidar_poses.csv -> {frame_id_str: 4x4 T_world_lidar}.

    Accepts either GPSTime (working slice) or ROSTime (objects-v1) as the
    timestamp column.
    """
    csv_path = Path(gt_root) / "applanix" / "lidar_poses.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"missing pose file: {csv_path}")
    poses: Dict[str, np.ndarray] = {}
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        # auto-detect the timestamp column
        fieldnames = reader.fieldnames or []
        ts_col = next((c for c in ("GPSTime", "ROSTime", "timestamp")
                       if c in fieldnames), None)
        if ts_col is None:
            raise ValueError(
                f"lidar_poses.csv has no timestamp column among "
                f"{{GPSTime, ROSTime, timestamp}}. Fields: {fieldnames}"
            )
        for row in reader:
            ts = str(int(row[ts_col]))
            R = _euler_zyx_to_R(
                float(row["roll"]),
                float(row["pitch"]),
                float(row["heading"]),
            )
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = R
            T[:3, 3] = [float(row["easting"]),
                        float(row["northing"]),
                        float(row["altitude"])]
            poses[ts] = T
    return poses


# ---------------------------------------------------------------------------
# Single-class tracker
# ---------------------------------------------------------------------------

class _Track:
    """One live tracked object — minimal KF on (x, y, vx, vy) in world frame."""

    def __init__(self, tid: int, x_w: float, y_w: float,
                 q_pos: float, q_vel: float, r_pos: float):
        self.tid = tid
        self.x = np.array([x_w, y_w, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([1.0, 1.0, 100.0, 100.0])
        self.Q_pos = q_pos
        self.Q_vel = q_vel
        self.R_pos = r_pos
        self.H = np.array([[1, 0, 0, 0],
                           [0, 1, 0, 0]], dtype=np.float64)
        self.miss = 0

    def predict(self, dt: float) -> Tuple[float, float]:
        F = np.array([[1, 0, dt, 0],
                      [0, 1, 0, dt],
                      [0, 0, 1, 0],
                      [0, 0, 0, 1]], dtype=np.float64)
        Q = np.diag([self.Q_pos * dt, self.Q_pos * dt,
                     self.Q_vel * dt, self.Q_vel * dt])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.miss += 1
        return float(self.x[0]), float(self.x[1])

    def update(self, z_w: np.ndarray) -> None:
        R = np.diag([self.R_pos, self.R_pos])
        y = z_w - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        self.miss = 0


def _track_class_stream(
    detections_by_frame: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    poses: Dict[str, np.ndarray],
    *,
    dist_threshold: float,
    max_age: int,
    min_birth_score: float,
    q_pos: float,
    q_vel: float,
    r_pos: float,
    id_offset: int,
) -> Dict[str, np.ndarray]:
    """Run the tracker over one class's detection stream.

    detections_by_frame: list of (frame_id_str, boxes (N,7), scores (N,), indices (N,))
                        — indices points back into the original per-frame box array
                        so we can write track IDs at the right positions.
    Returns: dict frame_id -> array of track_ids aligned with the original frame's box order.
    """
    out: Dict[str, np.ndarray] = {}
    tracks: List[_Track] = []
    next_id = id_offset + 1
    prev_ts_us: Optional[int] = None

    for frame_id, boxes, scores, orig_idx in detections_by_frame:
        # init the output array for this frame at -1 (no track)
        if frame_id not in out:
            out[frame_id] = np.full(boxes.shape[0], -1, dtype=np.int64)

        T_wl = poses.get(frame_id)
        if T_wl is None:
            # No pose for this frame; skip — leave track_ids = -1.
            prev_ts_us = None
            continue

        cur_ts_us = int(frame_id)
        dt = (cur_ts_us - prev_ts_us) * 1e-6 if prev_ts_us is not None else 0.1
        dt = float(max(min(dt, 1.0), 0.01))  # clamp to a sane range
        prev_ts_us = cur_ts_us

        # Predict every live track forward.
        if tracks:
            for t in tracks:
                t.predict(dt)
            # Kill tracks that have missed too many frames.
            tracks = [t for t in tracks if t.miss <= max_age]

        if boxes.shape[0] == 0:
            continue

        # Transform detection centres to world frame.
        det_xyz = np.concatenate(
            [boxes[:, :3], np.ones((boxes.shape[0], 1), dtype=np.float64)], axis=1
        )
        det_world = (T_wl @ det_xyz.T).T  # (N, 4)
        det_w_xy = det_world[:, :2]

        # Compute pairwise distance: tracks x detections.
        if tracks:
            track_xy = np.array([[t.x[0], t.x[1]] for t in tracks], dtype=np.float64)
            d_mat = np.linalg.norm(
                track_xy[:, None, :] - det_w_xy[None, :, :], axis=-1
            )
            # Forbid pairs beyond threshold.
            cost = d_mat.copy()
            cost[d_mat > dist_threshold] = 1e6
            rows, cols = linear_sum_assignment(cost)
        else:
            rows, cols = np.array([], dtype=int), np.array([], dtype=int)

        matched_dets = set()
        matched_tracks = set()
        for r, c in zip(rows, cols):
            if d_mat[r, c] > dist_threshold:
                continue
            tracks[r].update(det_w_xy[c])
            # out[frame_id] is class-local (size n_at_class). Use the local
            # detection index c, not orig_idx[c] (which is the full-frame index).
            # The caller scatters via orig_idx.
            out[frame_id][c] = tracks[r].tid
            matched_dets.add(int(c))
            matched_tracks.add(int(r))

        # Birth new tracks from unmatched detections that pass the score gate.
        for ci in range(boxes.shape[0]):
            if ci in matched_dets:
                continue
            if scores[ci] < min_birth_score:
                continue
            t = _Track(
                tid=next_id,
                x_w=float(det_w_xy[ci, 0]),
                y_w=float(det_w_xy[ci, 1]),
                q_pos=q_pos, q_vel=q_vel, r_pos=r_pos,
            )
            tracks.append(t)
            # Same fix: write at local index, not orig_idx[ci].
            out[frame_id][ci] = next_id
            next_id += 1

    return out


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

# Per-class ID namespace offsets so cross-class IDs never collide.
_CLASS_OFFSETS = {
    "Car":        1_000_000,
    "Pedestrian": 2_000_000,
    "Cyclist":    3_000_000,
    "Misc":       4_000_000,
}


def apply_simpletrack(
    preds: Dict[str, dict],
    gt_root: str | Path,
    *,
    classes: Sequence[str] = ("Car",),
    dist_threshold: float = 2.5,
    max_age: int = 12,
    min_birth_score: float = 0.3,
    q_pos: float = 0.5,
    q_vel: float = 1.0,
    r_pos: float = 0.5,
    override_existing: bool = False,
) -> Dict[str, dict]:
    """Return a new preds dict with track_ids populated by a post-hoc tracker.

    Operates only on classes listed in `classes` (default: ('Car',)). Detections
    of other classes pass through untouched.

    By default we DO NOT touch frames whose track_ids are already set (i.e.,
    the model came with its own tracker). Set override_existing=True to retrack
    everything from scratch — useful for a head-to-head "what would each model
    look like with the SAME post-hoc tracker" comparison.
    """
    poses = load_lidar_poses(gt_root)
    frame_ids = sorted(preds.keys(), key=lambda s: int(s) if s.isdigit() else hash(s))

    # Decide whether to track each frame's preds (override or fill-in-only).
    if not override_existing:
        any_tids = any(
            (v["track_ids"] >= 0).any()
            for v in preds.values() if v["track_ids"].size > 0
        )
        if any_tids:
            # Model already has a tracker — leave preds alone.
            return preds

    # Build per-class streams.
    out_preds: Dict[str, dict] = {fid: {
        "boxes": v["boxes"].copy(),
        "scores": v["scores"].copy(),
        "classes": v["classes"].copy(),
        "track_ids": v["track_ids"].copy(),
    } for fid, v in preds.items()}

    for cls in classes:
        offset = _CLASS_OFFSETS.get(cls, 9_000_000)
        stream: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
        for fid in frame_ids:
            entry = out_preds[fid]
            mask = np.array([c == cls for c in entry["classes"]], dtype=bool)
            if mask.size == 0:
                stream.append((fid, np.zeros((0, 7), dtype=np.float32),
                               np.zeros((0,), dtype=np.float32),
                               np.zeros((0,), dtype=np.int64)))
                continue
            boxes = entry["boxes"][mask]
            scores = entry["scores"][mask]
            orig_idx = np.flatnonzero(mask)
            stream.append((fid, boxes, scores, orig_idx))

        tids_by_frame = _track_class_stream(
            stream, poses,
            dist_threshold=dist_threshold,
            max_age=max_age,
            min_birth_score=min_birth_score,
            q_pos=q_pos, q_vel=q_vel, r_pos=r_pos,
            id_offset=offset,
        )
        # Scatter class-local tids back into the full-per-frame track_ids
        # via orig_idx (= positions of this class within the frame's preds).
        orig_idx_by_frame = {fid: orig_idx for fid, _, _, orig_idx in stream}
        for fid, tids in tids_by_frame.items():
            entry = out_preds[fid]
            orig_idx = orig_idx_by_frame[fid]
            assigned = tids >= 0
            if assigned.any():
                entry["track_ids"][orig_idx[assigned]] = tids[assigned]

    return out_preds


if __name__ == "__main__":
    """Quick CLI: load an MS3D pkl, post-track it, print track stats."""
    import argparse
    import json
    from . import pred_adapters

    p = argparse.ArgumentParser()
    p.add_argument("--gt-root", required=True)
    p.add_argument("--pred-path", required=True)
    p.add_argument("--pred-format", choices=("ms3d_pkl", "per_frame_json"),
                   default="ms3d_pkl")
    p.add_argument("--classes", default="Car")
    p.add_argument("--override-existing", action="store_true")
    args = p.parse_args()

    preds = pred_adapters.load(args.pred_format, args.pred_path)
    new_preds = apply_simpletrack(
        preds,
        gt_root=args.gt_root,
        classes=tuple(args.classes.split(",")),
        override_existing=args.override_existing,
    )
    tids = set()
    n_boxes_with_tid = 0
    for v in new_preds.values():
        for t in v["track_ids"]:
            if t >= 0:
                tids.add(int(t))
                n_boxes_with_tid += 1
    print(json.dumps({
        "frames": len(new_preds),
        "boxes_with_track_id": n_boxes_with_tid,
        "unique_track_ids": len(tids),
    }, indent=2))
