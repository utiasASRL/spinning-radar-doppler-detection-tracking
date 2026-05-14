"""Tracker interface scaffold.

A Tracker is a stateful object that processes per-frame Detections and emits
TrackedDetections (same boxes, plus stable track IDs).

Pipeline always invokes tracker.step(...) — the IdentityTracker is the default
no-op and just hands back the boxes with sequential IDs. To add real tracking
later, write tracking/<name>.py implementing this interface and select it via
the master CLI / config.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from lidar_gt.detectors.base import Detections


@dataclass
class TrackedDetections:
    detections: Detections
    track_ids: List[int]


class Tracker:
    name: str = "abstract"

    def reset(self) -> None:
        """Clear internal state (call between sequences)."""

    def step(self, detections: Detections, frame_meta: Optional[dict] = None) -> TrackedDetections:
        raise NotImplementedError
