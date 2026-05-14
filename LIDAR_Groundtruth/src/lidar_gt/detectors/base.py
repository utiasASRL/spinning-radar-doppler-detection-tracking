"""Detector interface + Detections dataclass shared across all model adapters."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np


@dataclass
class Detections:
    """Per-frame detection output in lidar frame.

    bboxes_3d: (N, 7) [x, y, z, dx, dy, dz, yaw] in lidar coords.
    scores:    (N,)
    labels:    (N,) integer class ids (model-specific).
    label_names: (N,) optional resolved string names (e.g. "car").
    track_ids:  (N,) optional persistent IDs from an upstream tracker. -1 = unassigned.
    """
    bboxes_3d: np.ndarray
    scores: np.ndarray
    labels: np.ndarray
    label_names: Optional[List[str]] = None
    track_ids: Optional[List[int]] = None

    def __len__(self) -> int:
        return self.bboxes_3d.shape[0]

    def filter_by_score(self, thr: float) -> "Detections":
        keep = self.scores >= thr
        return self._take(keep)

    def filter_by_label_name(self, names_keep) -> "Detections":
        if self.label_names is None:
            return self
        keep_set = {n.lower() for n in names_keep}
        keep = np.array([n.lower() in keep_set for n in self.label_names], dtype=bool)
        return self._take(keep)

    def filter_by_per_class_score(self, per_class_thr: dict, default: float = 0.0) -> "Detections":
        """Keep box i iff score[i] >= per_class_thr.get(label_name[i], default).

        Use to apply class-specific minimums on top of a global threshold —
        e.g. keep cars at 0.3 but require trucks/buses at 0.5."""
        if self.label_names is None or not per_class_thr:
            return self
        thrs = np.array([per_class_thr.get(n.lower(), default) for n in self.label_names],
                        dtype=np.float32)
        keep = self.scores >= thrs
        return self._take(keep)

    def _take(self, keep: np.ndarray) -> "Detections":
        idx = np.where(keep)[0]
        names = ([self.label_names[i] for i in idx]
                 if self.label_names is not None else None)
        tids = ([self.track_ids[i] for i in idx]
                if self.track_ids is not None else None)
        return Detections(
            bboxes_3d=self.bboxes_3d[keep],
            scores=self.scores[keep],
            labels=self.labels[keep],
            label_names=names,
            track_ids=tids,
        )

    def cross_class_nms(self, iou_thr: float = 0.3) -> "Detections":
        """Suppress duplicate boxes across class heads (e.g. nuScenes CenterPoint
        firing both 'car' and 'truck' on the same vehicle). Greedy on score, BEV
        AABB IoU. Conservative — only removes near-coincident duplicates."""
        n = len(self)
        if n <= 1:
            return self
        b = self.bboxes_3d
        # AABB on the BEV plane using the larger box dimension (yaw-agnostic).
        half = np.maximum(b[:, 3], b[:, 4]) / 2.0
        x1 = b[:, 0] - half; y1 = b[:, 1] - half
        x2 = b[:, 0] + half; y2 = b[:, 1] + half
        area = (x2 - x1) * (y2 - y1)
        order = np.argsort(-self.scores)
        keep_mask = np.zeros(n, dtype=bool)
        suppressed = np.zeros(n, dtype=bool)
        for idx in order:
            if suppressed[idx]:
                continue
            keep_mask[idx] = True
            xx1 = np.maximum(x1[idx], x1); yy1 = np.maximum(y1[idx], y1)
            xx2 = np.minimum(x2[idx], x2); yy2 = np.minimum(y2[idx], y2)
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            iou = inter / np.maximum(area[idx] + area - inter, 1e-6)
            iou[idx] = 0.0
            suppressed |= (iou > iou_thr)
        return self._take(keep_mask)


class Detector:
    """Abstract detector. Subclasses load a model and run inference on a point cloud."""

    name: str = "abstract"

    def __call__(self, points_path: str | Path) -> Detections:
        raise NotImplementedError
