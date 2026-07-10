"""RadarDetDataset — radar clips as a torch Dataset of (BEV image, target boxes).

Model-agnostic: a sample is the raw BEV image plus the radar-frame `Boxes` and
ignore mask. CenterNet-specific target encoding lives in the model, so any future
model consumes the same samples. `collate` stacks images and keeps the
variable-length boxes/ignore as Python lists (default collate can't batch `Boxes`).
"""
from __future__ import annotations
from typing import List, Tuple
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


class RadarDetDataset(Dataset):
    def __init__(self, clips: List[Tuple[RadarClip, RadarLabeler]]):
        self.clips = clips
        self.samples: List[Tuple[int, str]] = [
            (clip_idx, frame_id)
            for clip_idx, (clip, labeler) in enumerate(clips)
            for frame_id in clip.frame_ids()
            if labeler.has_gt_for(frame_id)
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        clip_idx, frame_id = self.samples[i]
        clip, labeler = self.clips[clip_idx]
        image = clip.image(frame_id)                       # (C, H, W) float32; power (+ doppler)
        boxes, ignore = labeler.boxes_for_radar(frame_id)  # radar-frame Boxes, bool[N]
        return {
            "image": torch.from_numpy(image),              # (C, H, W)
            "boxes": boxes,
            "ignore": ignore,
            "frame_id": frame_id,
            "clip": clip_idx,
        }


def collate(batch: List[dict]) -> dict:
    return {
        "image": torch.stack([sample["image"] for sample in batch]),  # (B, 1, H, W)
        "boxes": [sample["boxes"] for sample in batch],
        "ignore": [sample["ignore"] for sample in batch],
        "frame_id": [sample["frame_id"] for sample in batch],
        "clip": [sample["clip"] for sample in batch],
    }
