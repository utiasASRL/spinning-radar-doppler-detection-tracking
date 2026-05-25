"""SimpleTracker — online KF tracker that assigns track IDs to a stream of Boxes.

Constant-velocity KF on (x,y,vx,vy) in the world frame; greedy/Hungarian
association by world-frame centre distance; score-gated birth, age-gated death.
Operates on the common Boxes type; poses come from BoreasData.
"""
from __future__ import annotations
from typing import Dict, List, Sequence
import numpy as np
from scipy.optimize import linear_sum_assignment

from .boxes import Boxes


class _Track:
    def __init__(self, tid, x_w, y_w, q_pos, q_vel, r_pos):
        self.tid = tid
        self.x = np.array([x_w, y_w, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([1.0, 1.0, 100.0, 100.0])
        self.Q_pos, self.Q_vel, self.R_pos = q_pos, q_vel, r_pos
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)
        self.miss = 0

    def predict(self, dt):
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
        Q = np.diag([self.Q_pos * dt, self.Q_pos * dt, self.Q_vel * dt, self.Q_vel * dt])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.miss += 1

    def update(self, z_w):
        R = np.diag([self.R_pos, self.R_pos])
        y = z_w - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        self.miss = 0


class SimpleTracker:
    def __init__(self, dist_threshold: float = 2.5, max_age: int = 12,
                 min_birth_score: float = 0.3, q_pos: float = 0.5, q_vel: float = 1.0,
                 r_pos: float = 0.5, track_class: str = "Vehicle"):
        self.dist_threshold = dist_threshold
        self.max_age = max_age
        self.min_birth_score = min_birth_score
        self.q_pos, self.q_vel, self.r_pos = q_pos, q_vel, r_pos
        self.track_class = track_class

    def track(self, frame_ids: Sequence[str], boxes_by_frame: Dict[str, Boxes],
              poses: Dict[str, np.ndarray]) -> Dict[str, Boxes]:
        """Return new per-frame Boxes with track_ids set on the tracked class."""
        order = sorted(frame_ids, key=lambda s: int(s) if str(s).isdigit() else hash(s))
        tracks: List[_Track] = []
        next_id, prev_ts = 1, None
        out: Dict[str, Boxes] = {}

        for fid in order:
            b = boxes_by_frame[fid]
            tids = b.track_ids.copy()
            cls_local = np.where(b.labels == self.track_class)[0]
            T_wl = poses.get(fid)
            if T_wl is None or len(cls_local) == 0:
                out[fid] = Boxes(b.boxes, b.scores, b.labels, tids)
                continue

            ts = int(fid)
            dt = float(np.clip((ts - prev_ts) * 1e-6 if prev_ts is not None else 0.1, 0.01, 1.0))
            prev_ts = ts
            for t in tracks:
                t.predict(dt)
            tracks = [t for t in tracks if t.miss <= self.max_age]

            cen = b.boxes[cls_local, :3]
            world = (T_wl @ np.concatenate([cen, np.ones((len(cen), 1))], axis=1).T).T[:, :2]
            scores = b.scores[cls_local]

            matched = set()
            if tracks:
                txy = np.array([[t.x[0], t.x[1]] for t in tracks])
                dmat = np.linalg.norm(txy[:, None, :] - world[None, :, :], axis=-1)
                cost = dmat.copy(); cost[dmat > self.dist_threshold] = 1e6
                for r, c in zip(*linear_sum_assignment(cost)):
                    if dmat[r, c] > self.dist_threshold:
                        continue
                    tracks[r].update(world[c]); tids[cls_local[c]] = tracks[r].tid; matched.add(c)
            for c in range(len(cls_local)):
                if c in matched or scores[c] < self.min_birth_score:
                    continue
                tracks.append(_Track(next_id, world[c, 0], world[c, 1], self.q_pos, self.q_vel, self.r_pos))
                tids[cls_local[c]] = next_id; next_id += 1

            out[fid] = Boxes(b.boxes, b.scores, b.labels, tids)
        return out
