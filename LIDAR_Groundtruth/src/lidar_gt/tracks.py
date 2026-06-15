"""Per-track trajectories — the substrate for the planned downstream features.

The fused labels carry MS3D track IDs, so a "track" is just the time-ordered
sequence of one ID's boxes across frames. ``extract_tracks`` groups the per-frame
``Boxes`` into ``Track`` objects; that grouping is the natural place to build:

  * VELOCITY     finite-difference (or smoothed) world-frame centre over time, to
                 attach a per-frame velocity to each car. ``Track.world_centers``
                 + the frame timestamps give dt; pose comes from ``BoreasData``.
  * FILTERING    select "good" tracks to train the radar model on — e.g. by
                 length, score stability, motion plausibility. Add predicates that
                 consume ``Track`` and return the kept IDs.

Both are intentionally left as TODOs: this module only provides the trajectory
view they share. Keep new logic here (not in the labeler/fusion) so the labelling
pipeline stays a clean producer of ``final_ps_dict.pkl``.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np

from .boxes import Boxes


@dataclass
class Track:
    track_id: int
    frame_ids: List[str] = field(default_factory=list)   # time-ordered
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 7)))  # (T,7) per-frame box
    scores: np.ndarray = field(default_factory=lambda: np.zeros((0,)))

    def __len__(self) -> int:
        return len(self.frame_ids)

    @property
    def timestamps(self) -> np.ndarray:
        """Microsecond timestamps (Boreas frame_ids are integer micros)."""
        return np.array([int(f) for f in self.frame_ids], dtype=np.int64)

    def world_centers(self, poses: Dict[str, np.ndarray]) -> np.ndarray:
        """(T,3) box centres in the world frame, for velocity/motion analysis."""
        c = np.concatenate([self.boxes[:, :3], np.ones((len(self), 1))], axis=1)
        return np.stack([(poses[f] @ c[i])[:3] for i, f in enumerate(self.frame_ids)])


def extract_tracks(labels: Dict[str, Boxes], cls: str = "Vehicle") -> Dict[int, Track]:
    """Group fused per-frame Boxes into {track_id: Track}, time-ordered, for `cls`."""
    order = sorted(labels, key=lambda s: int(s) if str(s).isdigit() else hash(s))
    acc: Dict[int, Tuple[list, list, list]] = {}
    for f in order:
        b = labels[f]
        for i in range(len(b)):
            tid = int(b.track_ids[i])
            if tid < 0 or b.labels[i] != cls:
                continue
            fids, boxes, scores = acc.setdefault(tid, ([], [], []))
            fids.append(f)
            boxes.append(b.boxes[i])
            scores.append(b.scores[i])
    return {tid: Track(tid, fids, np.array(boxes), np.array(scores))
            for tid, (fids, boxes, scores) in acc.items()}
