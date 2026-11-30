"""Boxes — the common box representation that flows through the whole system.

A `Boxes` holds a set of 3D boxes for one frame as an (N,7) array
`[x, y, z, l, w, h, yaw]` plus optional per-box `scores`, `labels`, `track_ids`.
It knows geometry (corners, transform, projection, rendering) but nothing about
where the boxes came from or what they mean — detectors/fusion/eval/video all
produce and consume `Boxes`.

Yaw convention: `boxes[:, 6]` is the STANDARD CCW heading in the lidar frame
(the detector-ecosystem convention: OpenPCDet/mmdet3d/MS3D), i.e. the corner
rotation is C_lo = [[cos y, -sin y], [sin y, cos y]]. pyboreas stores the
OPPOSITE sign (its rot matrix is C(phi) = CCW(-phi), so stored phi = -heading);
that conversion happens exactly at the pyboreas boundary, in `from_pyboreas` /
`to_pyboreas` / `transform`. Detector predictions pass through unconverted.
(Historically the GT yaw was interpreted with the prediction convention — the
systematic GT sign flip found via exercises/rotation_exercises.ipynb.)
"""
from __future__ import annotations
from typing import Optional, Sequence
import colorsys
import numpy as np

from .util.transforms import yaw_to_rot2d, yaw_to_rot, rot_to_yaw, transform_points


def id_color(tid: int) -> tuple:
    """Stable, well-spread RGB (0-1) color for a track id (golden-ratio hue hashing)."""
    h = (int(tid) * 0.618033988749895) % 1.0
    return colorsys.hsv_to_rgb(h, 0.65, 1.0)


class Boxes:
    def __init__(self, boxes, scores=None, labels=None, track_ids=None, velocities=None):
        self.boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
        n = len(self.boxes)
        self.scores = np.ones(n) if scores is None else np.asarray(scores, dtype=np.float64).reshape(n)
        self.labels = (np.array(["Vehicle"] * n, dtype=object) if labels is None
                       else np.asarray(labels, dtype=object).reshape(n))
        self.track_ids = (np.full(n, -1, dtype=np.int64) if track_ids is None
                          else np.asarray(track_ids, dtype=np.int64).reshape(n))
        # optional per-box world-frame velocity [vx, vy] (m/s); None unless the labels
        # carry it (MCTrack output). It is a world-frame vector, so transform() leaves
        # it unchanged — the BEV renderer converts to display axes via the ego pose.
        self.velocities = (None if velocities is None
                           else np.asarray(velocities, dtype=np.float64).reshape(n, 2))

    # ---- constructors -------------------------------------------------------
    @classmethod
    def empty(cls) -> "Boxes":
        return cls(np.zeros((0, 7)))

    @classmethod
    def from_pyboreas(cls, bbs) -> "Boxes":
        """Build from a pyboreas BoundingBoxes object."""
        if not bbs.bbs:
            return cls.empty()
        arr, sc, lab, tids = [], [], [], []
        for bb in bbs.bbs:
            x, y, z = bb.pos.ravel()[:3]
            l, w, h = bb.extent.ravel()[:3]
            arr.append([x, y, z, l, w, h, -rot_to_yaw(bb.rot)])  # pyboreas phi -> standard heading
            s = getattr(bb, "score", None)
            sc.append(1.0 if (s is None or s < 0) else float(s))   # GT has score -1; treat as 1.0
            lab.append(bb.label)
            uid = getattr(bb, "uuid", None)
            tids.append(int(uid) if isinstance(uid, (int, np.integer)) else
                        (int(str(uid).replace("-", "")[:15], 16) % (2**31) if uid else -1))
        return cls(np.array(arr), scores=sc, labels=lab, track_ids=tids)

    def to_pyboreas(self):
        """Build a pyboreas BoundingBoxes (correct yaw convention) for eval/projection."""
        from pyboreas.data.bounding_boxes import BoundingBoxes, BoundingBox
        from .util.transforms import yaw_to_rot
        bbs = BoundingBoxes()
        for i, b in enumerate(self.boxes):
            pos = np.array([b[0], b[1], b[2]], dtype=np.float64).reshape(3, 1)
            ext = np.array([b[3], b[4], b[5]], dtype=np.float64).reshape(3, 1)
            bbs.bbs.append(BoundingBox(pos, ext, yaw_to_rot(-b[6]), str(self.labels[i]),
                                       score=float(self.scores[i])))  # standard heading -> pyboreas phi
        return bbs

    # ---- access -------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.boxes)

    def __getitem__(self, mask) -> "Boxes":
        v = None if self.velocities is None else self.velocities[mask]
        return Boxes(self.boxes[mask], self.scores[mask], self.labels[mask], self.track_ids[mask], v)

    @property
    def centers(self) -> np.ndarray:
        return self.boxes[:, :3]

    @property
    def yaws(self) -> np.ndarray:
        return self.boxes[:, 6]

    # ---- geometry (canonical convention) ------------------------------------
    def corners_bev(self) -> np.ndarray:
        """(N,4,2) BEV corners in the lidar frame. c_l = o_l + C_lo @ c_o."""
        out = np.zeros((len(self), 4, 2))
        for i, b in enumerate(self.boxes):
            x, y, _, l, w, _, yaw = b
            half = np.array([[l / 2, w / 2], [l / 2, -w / 2], [-l / 2, -w / 2], [-l / 2, w / 2]])
            C_lo = yaw_to_rot2d(-yaw)                     # standard CCW(yaw) = pyboreas C(-yaw)
            out[i] = np.array([x, y]) + (C_lo @ half.T).T
        return out

    def corners_3d(self) -> np.ndarray:
        """(N,8,3) 3D corners in the lidar frame (bottom 4 then top 4)."""
        out = np.zeros((len(self), 8, 3))
        for i, b in enumerate(self.boxes):
            x, y, z, l, w, h, yaw = b
            xs = np.array([l / 2, l / 2, -l / 2, -l / 2])
            ys = np.array([w / 2, -w / 2, -w / 2, w / 2])
            base = np.stack([np.concatenate([xs, xs]), np.concatenate([ys, ys]),
                             np.concatenate([np.full(4, -h / 2), np.full(4, h / 2)])], axis=1)
            C = yaw_to_rot(-yaw)                          # standard CCW(yaw) = pyboreas C(-yaw)
            out[i] = np.array([x, y, z]) + (C @ base.T).T
        return out

    # ---- transforms / filters ----------------------------------------------
    def transform(self, T: np.ndarray) -> "Boxes":
        """Rigid-transform centres by 4x4 T and rotate yaw accordingly."""
        new = self.boxes.copy()
        new[:, :3] = transform_points(T, self.boxes[:, :3])
        dyaw = -rot_to_yaw(np.asarray(T)[:3, :3])  # standard angle of T's rotation
        new[:, 6] = self.boxes[:, 6] + dyaw
        return Boxes(new, self.scores, self.labels, self.track_ids, self.velocities)

    def filter_by_score(self, thr: float) -> "Boxes":
        return self[self.scores >= thr]

    def filter_by_class(self, names: Sequence[str]) -> "Boxes":
        return self[np.isin(self.labels, list(names))]

    def shift_z(self, dz: float) -> "Boxes":
        new = self.boxes.copy(); new[:, 2] += dz
        return Boxes(new, self.scores, self.labels, self.track_ids, self.velocities)

    # ---- rendering ----------------------------------------------------------
    def render_bev(self, ax, color="#00ff00", lw=1.4, draw_heading=True, label_ids=False,
                   front_color=None, draw_score=False, color_by_id=False, id_fontsize=5):
        corners = self.corners_bev()
        for i in range(len(self)):
            c = id_color(self.track_ids[i]) if (color_by_id and self.track_ids[i] >= 0) else color
            poly = np.vstack([corners[i], corners[i][:1]])
            ax.plot(poly[:, 0], poly[:, 1], color=c, linewidth=lw)
            if front_color is not None:                      # highlight the front edge (corners 0-1)
                fe = corners[i][[0, 1]]
                ax.plot(fe[:, 0], fe[:, 1], color=front_color, linewidth=lw * 1.8)
            if draw_heading:
                front = corners[i][[0, 1]].mean(axis=0)
                ax.plot([self.boxes[i, 0], front[0]], [self.boxes[i, 1], front[1]],
                        color=(front_color or c), linewidth=lw * 0.7, alpha=0.8)
            # clip_on: matplotlib text defaults to clip_on=False, so an id whose box has
            # left the panel keeps drawing in the margin outside the axes long after the
            # box itself is gone. Both labels must clip to the panel like the box does.
            if label_ids and self.track_ids[i] >= 0:
                import matplotlib.patheffects as pe
                ax.text(self.boxes[i, 0], self.boxes[i, 1], str(self.track_ids[i]),
                        color=c, fontsize=id_fontsize, ha="center", va="center", weight="bold",
                        clip_on=True,
                        path_effects=[pe.withStroke(linewidth=max(1.5, id_fontsize * 0.35), foreground="black")])
            if draw_score:
                ax.text(self.boxes[i, 0], self.boxes[i, 1] + 1.2, f"{self.scores[i]:.2f}",
                        color=c, fontsize=4, ha="center", va="bottom", clip_on=True)

    def project_to_image(self, lidar2img: np.ndarray):
        """Return a list of (8,3) homogeneous corner arrays [u*d, v*d, d] (one per
        box). The caller divides by depth d and must skip boxes with any d<=0
        (corners behind the camera) — see VideoBuilder._draw_proj."""
        P = np.asarray(lidar2img, dtype=np.float64)
        return [np.concatenate([c, np.ones((8, 1))], axis=1) @ P.T for c in self.corners_3d()]
