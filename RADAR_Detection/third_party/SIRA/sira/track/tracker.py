"""KF tracker with MCTrack association (SIRA Alg 1): predict -> associate (Hungarian on
Eq 11 similarity) -> update -> delete -> initialize. gamma gates candidates, beta births."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from .kf import KalmanBox
from .assoc import similarity_matrix


class Track:
    _next = 1

    def __init__(self, box, score, frame_idx, vel=None):
        self.id = Track._next
        Track._next = Track._next + 1
        self.kf = KalmanBox(box, vel)
        self.obs = {frame_idx: np.array(box[:5], dtype=np.float64)}  # frame -> (cx,cy,w,h,th)
        self.last_center = np.array(box[:2], dtype=np.float64)
        self.last_frame = frame_idx
        self.score = score
        self.hits = 1
        self.time_since_update = 0
        self.predicted = np.array(box[:4], dtype=np.float64)

    def predict(self):
        self.predicted = self.kf.predict()
        self.time_since_update += 1
        return self.predicted

    def velocity_dir(self):
        """Direction of last observed motion (px/frame), None if <2 observations."""
        ks = sorted(self.obs)
        if len(ks) < 2:
            return None
        a, b = self.obs[ks[-2]], self.obs[ks[-1]]
        dt = ks[-1] - ks[-2]
        return (b[:2] - a[:2]) / max(dt, 1)

    def update(self, box, score, frame_idx, oru=False):
        if oru and frame_idx - self.last_frame > 1:
            # observation-centric re-update: virtual updates along the interpolated
            # trajectory over the missed frames (OC-SORT's ORU, simplified in-place)
            gap = frame_idx - self.last_frame
            prev = self.obs[self.last_frame]
            for g in range(1, gap):
                vb = prev[:4] + (np.asarray(box[:4]) - prev[:4]) * (g / gap)
                self.kf.update(vb)
        self.kf.update(box)
        self.obs[frame_idx] = np.array(box[:5], dtype=np.float64)
        self.last_center = np.array(box[:2], dtype=np.float64)
        self.last_frame = frame_idx
        self.score = score
        self.hits += 1
        self.time_since_update = 0


class SiraTracker:
    def __init__(self, sim="mctrack", lam=0.5, det_thr=0.08, birth_thr=0.20,
                 max_age=4, min_hits=1, min_sim=0.0,
                 birth_vel=False, ocm_weight=0.0, oru=False):
        self.sim, self.lam = sim, lam
        self.det_thr, self.birth_thr = det_thr, birth_thr
        self.max_age, self.min_hits, self.min_sim = max_age, min_hits, min_sim
        self.birth_vel = birth_vel          # seed KF velocity from DEst d(T|T-1)
        self.ocm_weight = ocm_weight        # OC-SORT motion-direction consistency
        self.oru = oru                      # OC-SORT re-update over missed frames
        self.tracks = []

    def reset(self):
        self.tracks = []

    def step(self, frame_idx, boxes, scores, dirs=None):
        """boxes (m,5) crop coords, scores (m,), dirs (m,T-1,2) or None.
        Returns list of (track_id, box(5,), score) for tracks reported this frame."""
        keep = scores > self.det_thr
        boxes, scores = boxes[keep], scores[keep]
        dirs = dirs[keep] if dirs is not None else None

        for t in self.tracks:
            t.predict()

        S = similarity_matrix(self.tracks, boxes, dirs, frame_idx, self.sim, self.lam)
        if self.ocm_weight and S.size:
            for i, t in enumerate(self.tracks):
                v = t.velocity_dir()
                if v is None or np.linalg.norm(v) < 1e-6:
                    continue
                for j in range(len(boxes)):
                    d = boxes[j][:2] - t.last_center
                    if np.linalg.norm(d) < 1e-6:
                        continue
                    ang = abs(np.arctan2(np.cross(v, d), np.dot(v, d)))
                    S[i, j] -= self.ocm_weight * ang / np.pi
        matched_t, matched_d = set(), set()
        if S.size:
            rows, cols = linear_sum_assignment(-S)
            for i, j in zip(rows, cols):
                if S[i, j] >= self.min_sim:
                    self.tracks[i].update(boxes[j], scores[j], frame_idx, oru=self.oru)
                    matched_t.add(i)
                    matched_d.add(j)

        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        for j in range(len(boxes)):
            if j not in matched_d and scores[j] > self.birth_thr:
                vel = None
                if self.birth_vel and dirs is not None and len(dirs):
                    vel = np.asarray(dirs[j][0], dtype=np.float64)
                self.tracks.append(Track(boxes[j], scores[j], frame_idx, vel=vel))

        out = []
        for t in self.tracks:
            if t.time_since_update == 0 and t.hits >= self.min_hits:
                out.append((t.id, t.obs[frame_idx], t.score))
        return out
