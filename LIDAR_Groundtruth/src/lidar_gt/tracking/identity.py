"""No-op tracker. Assigns a fresh sequential ID to every detection in every
frame. Useful as a placeholder so the pipeline can always render IDs without
needing any tracking logic wired up yet."""
from __future__ import annotations

from typing import Optional

from lidar_gt.detectors.base import Detections
from .base import Tracker, TrackedDetections


class IdentityTracker(Tracker):
    name = "identity"

    def __init__(self) -> None:
        self._next_id = 0

    def reset(self) -> None:
        self._next_id = 0

    def step(self, detections: Detections, frame_meta: Optional[dict] = None) -> TrackedDetections:
        ids = list(range(self._next_id, self._next_id + len(detections)))
        self._next_id += len(detections)
        return TrackedDetections(detections=detections, track_ids=ids)
