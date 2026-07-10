"""BEV data augmentation — model-agnostic geometric transforms for training.

Operates on a sample's `(image, boxes, ignore)` triple *before* the model, so any
`Detector` benefits with no model-specific code. Top-down metric BEV makes rotation
and flips "free": there is no canonical up, and the radar's range-rings/azimuth-
spokes are centred on the ego, so rotating about the image centre keeps the scan
self-consistent. Translation/crop/scale are deliberately excluded — they move the
ego off-centre (unphysical for a radar scan) or break the fixed metric car size.

Every op is one 2x2 metric map `A` (rotation composed with optional axis flips):
  - box centres: (x, y) -> A @ (x, y)
  - box heading: rotated as a DIRECTION VECTOR through A (atan2(A @ [cos,sin])),
    which stays correct under reflection (a flip), unlike additive-yaw.
  - image: warped by the matching pixel-space map A_px = M A M^-1, where
    M = [[0,1],[-1,0]] is `BevGrid`'s metric->pixel linear part. This guarantees
    the image and the boxes move together (see tests/test_augment.py).

Use only on the train split (val/test must stay un-augmented):
    train_set = AugmentedDataset(train_set, build_augment(cfg, grid))
"""
from __future__ import annotations
import math
import random
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

from lidar_gt.boxes import Boxes
from .bev import BevGrid

# BevGrid metric (x fwd, y left) -> pixel-centred (col, row):  p_px = (1/res) * M @ p
_M = np.array([[0.0, 1.0], [-1.0, 0.0]])
_M_INV = np.array([[0.0, -1.0], [1.0, 0.0]])


class BevAugment:
    """Random BEV rotation (about centre) + optional horizontal/vertical flips.

    `rotation_deg` is the half-range: the angle is uniform in [-rotation_deg,
    rotation_deg]. `p_hflip`/`p_vflip` are per-call flip probabilities. Pass an
    `rng` (a `random.Random`) for deterministic sampling; otherwise the stdlib
    `random` module is used, which a torch DataLoader re-seeds per worker.
    """

    def __init__(self, grid: BevGrid, rotation_deg: float = 180.0,
                 p_hflip: float = 0.5, p_vflip: float = 0.5, rng=None):
        self.grid = grid
        self.rotation_deg = float(rotation_deg)
        self.p_hflip = float(p_hflip)
        self.p_vflip = float(p_vflip)
        self.rng = rng or random

    def __call__(self, image, boxes, ignore):
        rotation_deg = self.rng.uniform(-self.rotation_deg, self.rotation_deg)
        hflip = self.rng.random() < self.p_hflip
        vflip = self.rng.random() < self.p_vflip
        return self.apply(image, boxes, ignore, rotation_deg, hflip, vflip)

    # ---- deterministic core (tested directly) -------------------------------
    def apply(self, image, boxes, ignore, rotation_deg, hflip, vflip):
        """Apply a specific transform. image: (H,W) or (C,H,W) float32. Radial velocity
        is invariant under rotation/reflection, so doppler channels warp like power."""
        A = self._metric_matrix(rotation_deg, hflip, vflip)
        image = self._warp_image(image, A)
        boxes, ignore = self._transform_boxes(boxes, ignore, A)
        return image, boxes, ignore

    @staticmethod
    def _metric_matrix(rotation_deg, hflip, vflip) -> np.ndarray:
        a = math.radians(rotation_deg)
        c, s = math.cos(a), math.sin(a)
        R = np.array([[c, -s], [s, c]])
        F = np.diag([-1.0 if vflip else 1.0,   # x -> -x : vertical (up-down) flip
                     -1.0 if hflip else 1.0])   # y -> -y : horizontal (left-right) flip
        return F @ R

    def _warp_image(self, image, A) -> np.ndarray:
        A_px = _M @ A @ _M_INV
        center = np.array([self.grid.center, self.grid.center])  # (col, row), square grid
        affine = np.zeros((2, 3))
        affine[:, :2] = A_px
        affine[:, 2] = center - A_px @ center                    # rotate/flip about centre
        H, W = image.shape[-2:]
        if image.ndim == 2:                                      # (H,W) power-only
            return cv2.warpAffine(np.ascontiguousarray(image, dtype=np.float32),
                                  affine, (W, H), flags=cv2.INTER_LINEAR, borderValue=0.0)
        hwc = np.ascontiguousarray(np.transpose(image, (1, 2, 0)), dtype=np.float32)  # (C,H,W)->(H,W,C)
        warped = cv2.warpAffine(hwc, affine, (W, H), flags=cv2.INTER_LINEAR, borderValue=0.0)
        if warped.ndim == 2:                                     # cv2 drops a singleton channel
            warped = warped[..., None]
        return np.transpose(warped, (2, 0, 1))

    def _transform_boxes(self, boxes, ignore, A):
        ignore = np.asarray(ignore)
        if len(boxes) == 0:
            return boxes, ignore
        arr = boxes.boxes.copy()
        arr[:, :2] = boxes.boxes[:, :2] @ A.T                    # centres
        dirs = np.stack([np.cos(boxes.boxes[:, 6]), np.sin(boxes.boxes[:, 6])], 1) @ A.T
        arr[:, 6] = np.arctan2(dirs[:, 1], dirs[:, 0])           # heading (reflection-safe)
        out = Boxes(arr, boxes.scores, boxes.labels, boxes.track_ids)
        r = self.grid.range_m                                    # re-crop to the BEV extent
        keep = (np.abs(arr[:, 0]) <= r) & (np.abs(arr[:, 1]) <= r)
        return out[keep], ignore[keep]


class AugmentedDataset(Dataset):
    """Wrap a Dataset (e.g. the train Subset) and apply a transform per sample.

    Keeps the base Dataset pure so val/test, which share it, stay un-augmented.
    """

    def __init__(self, base, transform):
        self.base = base
        self.transform = transform

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int) -> dict:
        sample = self.base[i]
        image, boxes, ignore = self.transform(sample["image"].numpy(),   # (C,H,W)
                                               sample["boxes"], sample["ignore"])
        out = dict(sample)
        out["image"] = torch.from_numpy(np.ascontiguousarray(image))     # (C,H,W)
        out["boxes"] = boxes
        out["ignore"] = ignore
        return out


def build_augment(cfg, grid, seed=42):
    """Build a BevAugment from cfg.train.augment, or None if the block is absent."""
    random.seed(seed)     # reproducible augmentation; DataLoader workers reseed their own
    np.random.seed(seed)  # `random` from the torch seed, so this covers the num_workers=0 path
    aug = getattr(getattr(cfg, "train", None), "augment", None)
    if aug is None:
        return None
    return BevAugment(grid,
                      rotation_deg=getattr(aug, "rotation_deg", 180.0),
                      p_hflip=getattr(aug, "p_hflip", 0.5),
                      p_vflip=getattr(aug, "p_vflip", 0.5))
