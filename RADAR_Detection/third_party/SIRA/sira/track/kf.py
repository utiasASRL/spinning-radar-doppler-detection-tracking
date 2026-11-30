"""SORT-style constant-velocity Kalman filter on [cx, cy, s, r] (s=area, r=aspect)."""
import numpy as np


def xywh_to_z(box):
    cx, cy, w, h = box[:4]
    return np.array([cx, cy, w * h, w / max(h, 1e-6)], dtype=np.float64)


def x_to_xywh(x):
    s, r = max(x[2], 1e-6), max(x[3], 1e-6)
    w = np.sqrt(s * r)
    h = s / w
    return np.array([x[0], x[1], w, h], dtype=np.float64)


class KalmanBox:
    def __init__(self, box, vel=None):
        self.x = np.zeros(7)
        self.x[:4] = xywh_to_z(box)
        if vel is not None:
            self.x[4:6] = vel                   # birth-velocity prior (px/frame)
        self.F = np.eye(7)
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1.0
        self.H = np.zeros((4, 7))
        self.H[:4, :4] = np.eye(4)
        self.P = np.eye(7) * 10.0
        self.P[4:, 4:] *= 1000.0
        self.Q = np.eye(7)
        self.Q[4:, 4:] *= 0.01
        self.Q[-1, -1] *= 0.01
        self.R = np.diag([1.0, 1.0, 10.0, 10.0])

    def predict(self):
        if self.x[2] + self.x[6] <= 0:          # keep area positive
            self.x[6] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return x_to_xywh(self.x)

    def update(self, box):
        z = xywh_to_z(box)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P

    def state_xywh(self):
        return x_to_xywh(self.x)
