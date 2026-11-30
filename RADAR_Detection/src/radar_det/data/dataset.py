"""RadarDetDataset — radar clips as a torch Dataset of (BEV image, target boxes).

Model-agnostic: a sample is the raw BEV image plus the radar-frame `Boxes` and
ignore mask. CenterNet-specific target encoding lives in the model, so any future
model consumes the same samples. `collate` stacks images and keeps the
variable-length boxes/ignore as Python lists (default collate can't batch `Boxes`).
"""
from __future__ import annotations
from typing import List, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset, Subset

from .radar import RadarClip
from .labels import RadarLabeler


def temporal_split(dataset: "RadarDetDataset", fractions=(0.7, 0.15, 0.15)):
    """Contiguous train/val/test split over the dataset's (time-ordered) samples."""
    num_samples = len(dataset)
    train_end = int(num_samples * fractions[0])
    val_end = train_end + int(num_samples * fractions[1])
    return (Subset(dataset, range(0, train_end)),
            Subset(dataset, range(train_end, val_end)),
            Subset(dataset, range(val_end, num_samples)))


def route_split(dataset: "RadarDetDataset", clip_seqs: List[str], val_seqs, test_seqs):
    """Whole-route train/val/test split: every sample of a clip goes to one split by its
    sequence id (val_seqs/test_seqs; the rest train). `clip_seqs` is the sequence id per
    clip, in dataset clip order. Time order within each split is preserved."""
    val_ids, test_ids = set(val_seqs), set(test_seqs)
    unknown = (val_ids | test_ids) - set(clip_seqs)
    if unknown:
        raise ValueError(f"route_split: unknown sequence(s) {sorted(unknown)}")
    groups = {"train": [], "val": [], "test": []}
    for i, (clip_idx, _) in enumerate(dataset.samples):
        seq = clip_seqs[clip_idx]
        groups["val" if seq in val_ids else "test" if seq in test_ids else "train"].append(i)
    return (Subset(dataset, groups["train"]), Subset(dataset, groups["val"]),
            Subset(dataset, groups["test"]))


class RadarDetDataset(Dataset):
    """Samples are single BEV frames by default. With `n_frames > 1` a sample is a stack of
    `n_frames` consecutive frames spaced `tau` apart, ending at the labelled frame (so index -1
    is always the current frame, matching RaFD). Multi-frame samples also carry `flow_pairs`:
    (M,4) [cx_t, cy_t, cx_prev, cy_prev] BEV-pixel centres of boxes sharing a track id between the
    current frame and t-tau — the supervision RaFD's flow branch needs. Track ids come from the
    MCTrack labels; without them no pairs are produced and the flow loss simply has nothing to
    match (it is masked to supervised pixels)."""

    def __init__(self, clips: List[Tuple[RadarClip, RadarLabeler]], n_frames: int = 1, tau: int = 1,
                 per_frame_boxes: bool = False):
        self.clips = clips
        self.n_frames = int(n_frames)
        self.tau = int(tau)
        # per_frame_boxes: also return boxes/ignore for EVERY frame of the stack (SIRA
        # supervises detection at all T frames and pairs objects across frames by track id).
        self.per_frame_boxes = bool(per_frame_boxes)
        # per-clip frame order, so a sample can walk back tau steps within its own clip
        self._order = [list(clip.frame_ids()) for clip, _ in clips]
        self._pos = [{fid: i for i, fid in enumerate(order)} for order in self._order]
        self.samples: List[Tuple[int, str]] = [
            (clip_idx, frame_id)
            for clip_idx, (clip, labeler) in enumerate(clips)
            for frame_id in clip.frame_ids()
            if labeler.has_gt_for(frame_id)
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def _history_ids(self, clip_idx: int, frame_id: str) -> List[str]:
        """Frame ids for the stack, oldest -> current. Clamped at the clip start, so early frames
        repeat the first frame rather than crossing a clip boundary (zero apparent motion)."""
        order = self._order[clip_idx]
        k = self._pos[clip_idx][frame_id]
        idx = [max(0, k - self.tau * (self.n_frames - 1 - j)) for j in range(self.n_frames)]
        return [order[i] for i in idx]

    def _flow_pairs(self, clip, labeler, cur_id: str, prev_id: str, cur_boxes):
        """Match current-frame boxes to the previous frame by track id -> (M,4) pixel centres."""
        if cur_id == prev_id or len(cur_boxes) == 0:
            return np.zeros((0, 4), dtype=np.float32)
        prev_boxes, _ = labeler.boxes_for_radar(prev_id)
        if len(prev_boxes) == 0:
            return np.zeros((0, 4), dtype=np.float32)
        prev_of = {int(t): i for i, t in enumerate(prev_boxes.track_ids) if int(t) >= 0}
        rows = []
        for i, t in enumerate(cur_boxes.track_ids):
            j = prev_of.get(int(t))
            if int(t) < 0 or j is None:
                continue
            cc, cr = clip.grid.metric_to_pixel(cur_boxes.boxes[i, 0], cur_boxes.boxes[i, 1])
            pc, pr = clip.grid.metric_to_pixel(prev_boxes.boxes[j, 0], prev_boxes.boxes[j, 1])
            rows.append([float(cc), float(cr), float(pc), float(pr)])
        return np.asarray(rows, dtype=np.float32).reshape(-1, 4)

    def __getitem__(self, i: int) -> dict:
        clip_idx, frame_id = self.samples[i]
        clip, labeler = self.clips[clip_idx]
        boxes, ignore = labeler.boxes_for_radar(frame_id)  # radar-frame Boxes, bool[N]
        sample = {"boxes": boxes, "ignore": ignore, "frame_id": frame_id, "clip": clip_idx}
        if self.n_frames == 1:
            sample["image"] = torch.from_numpy(clip.image(frame_id))          # (C, H, W)
            return sample
        ids = self._history_ids(clip_idx, frame_id)
        stack = np.stack([clip.image(fid) for fid in ids])                    # (T, C, H, W)
        sample["image"] = torch.from_numpy(stack)
        sample["flow_pairs"] = torch.from_numpy(
            self._flow_pairs(clip, labeler, frame_id, ids[-1 - 1] if len(ids) > 1 else frame_id, boxes))
        if self.per_frame_boxes:
            per = [labeler.boxes_for_radar(fid) for fid in ids]               # [(Boxes, ignore)]
            sample["boxes_t"] = [b for b, _ in per]
            sample["ignore_t"] = [ig for _, ig in per]
        return sample


def collate(batch: List[dict]) -> dict:
    out = {
        "image": torch.stack([sample["image"] for sample in batch]),  # (B,C,H,W) or (B,T,C,H,W)
        "boxes": [sample["boxes"] for sample in batch],
        "ignore": [sample["ignore"] for sample in batch],
        "frame_id": [sample["frame_id"] for sample in batch],
        "clip": [sample["clip"] for sample in batch],
    }
    if "flow_pairs" in batch[0]:                                       # multi-frame only; ragged
        out["flow_pairs"] = [sample["flow_pairs"] for sample in batch]
    if "boxes_t" in batch[0]:                                          # per-frame targets (SIRA)
        out["boxes_t"] = [sample["boxes_t"] for sample in batch]
        out["ignore_t"] = [sample["ignore_t"] for sample in batch]
    return out
