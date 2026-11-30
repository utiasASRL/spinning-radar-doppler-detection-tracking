"""SIRA (arXiv:2411.02220) as a radar_det Detector, trained from scratch on Boreas RT.

Wraps the reproduction in third_party/SIRA; the network is unmodified. Boundary adapter
between radar_det's metric radar-frame world and SIRA's BEV-pixel world, using the SAME
verified conventions as rafd_det.py:

  radar_det Boxes (x,y,z,l,w,h,yaw) metres, radar frame  <->  (cx,cy,w,h,theta) pixels
  w_px = l/res (extent along theta), h_px = w/res, theta = yaw - pi/2.

SIRA specifics vs RaFD:
  * Detection is supervised at ALL T frames and the DEst head pairs objects across
    frames by track id -> the dataset must run with per_frame_boxes=true (boxes_t /
    ignore_t in the batch). Boxes without a track id get unique placeholder ids so
    they contribute to detection but never to a DEst pair.
  * The backbone consumes U cyclically channel-stacked frames, so multi-channel BEV
    inputs (doppler channels etc.) are not supported here (power-only, C=1).
  * predict_track() also returns DEst pseudo-directions per detection (metres,
    movement from frame T-1-tau to current) for the tracking stage.
"""
from __future__ import annotations
import math
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch

from .base import Detector
from ..data.bev import BevGrid
from lidar_gt.boxes import Boxes

_SIRA_ROOT = Path(__file__).resolve().parents[3] / "third_party" / "SIRA"
if str(_SIRA_ROOT) not in sys.path:
    sys.path.insert(0, str(_SIRA_ROOT))


def _metric_to_pixel_boxes(grid: BevGrid, boxes: Boxes, ignore=None):
    """radar-frame Boxes -> ((N,5) [cx,cy,w,h,theta] px, (N,) int track ids); ignored dropped.
    Boxes lacking a track id (<0 or None) get unique negative ids (never DEst-paired)."""
    if len(boxes) == 0:
        return torch.zeros(0, 5, dtype=torch.float32), torch.zeros(0, dtype=torch.int64)
    keep = np.ones(len(boxes), dtype=bool) if ignore is None else ~np.asarray(ignore, dtype=bool)
    arr = boxes.boxes[keep]
    if len(arr) == 0:
        return torch.zeros(0, 5, dtype=torch.float32), torch.zeros(0, dtype=torch.int64)
    col, row = grid.metric_to_pixel(arr[:, 0], arr[:, 1])
    pix = np.stack([col, row,
                    arr[:, 3] / grid.resolution,
                    arr[:, 4] / grid.resolution,
                    arr[:, 6] - math.pi / 2.0], axis=1)
    tids = boxes.track_ids
    if tids is None:
        ids = np.full(len(boxes), -1, dtype=np.int64)
    else:
        ids = np.asarray([int(t) for t in tids], dtype=np.int64)
    ids = ids[keep]
    bad = ids < 0
    ids[bad] = -1000 - np.arange(int(bad.sum()))          # unique, never matches across frames
    return (torch.from_numpy(np.ascontiguousarray(pix, dtype=np.float32)),
            torch.from_numpy(ids))


class SIRADetector(Detector):
    def __init__(self, grid: BevGrid = None, in_channels: int = 1, depth: int = 34,
                 n_frames: int = 4, U: int = 2, tau: int = 1, C: int = 64, K: int = 8,
                 d_pos: int = 64, H1: int = 2, H2: int = 2, L: int = 1, n_heads: int = 4,
                 det_topk: int = 32, use_dest: bool = True, pretrained: bool = False,
                 score_thr: float = 0.3, box_z: float = 0.0, box_h: float = 1.7,
                 loss_weights: dict = None):
        super().__init__()
        assert in_channels == 1, "SIRA stacks U frames on the channel dim; power-only input"
        from sira.models.sira import SIRA

        self.grid = grid or BevGrid()
        self.n_frames, self.tau = int(n_frames), int(tau)
        self.score_thr, self.box_z, self.box_h = score_thr, box_z, box_h
        self.net = SIRA(depth=depth, n_frames=n_frames, U=U, C=C, K=K, d_pos=d_pos,
                        H1=H1, H2=H2, L=L, n_heads=n_heads, merge="max",
                        use_dest=use_dest, pretrained=pretrained, det_topk=det_topk)
        self.loss_weights = loss_weights or {}

    def _to_boxes(self, pix: np.ndarray, scores: np.ndarray) -> Boxes:
        if len(pix) == 0:
            return Boxes.empty()
        x, y = self.grid.pixel_to_metric(pix[:, 0], pix[:, 1])
        n = len(x)
        arr = np.stack([x, y, np.full(n, self.box_z),
                        pix[:, 2] * self.grid.resolution,
                        pix[:, 3] * self.grid.resolution,
                        np.full(n, self.box_h),
                        pix[:, 4] + math.pi / 2.0], axis=1)
        return Boxes(arr, scores=np.asarray(scores, dtype=np.float64), labels=["Vehicle"] * n)

    def _stack(self, images: torch.Tensor) -> torch.Tensor:
        if images.dim() == 4:
            images = images.unsqueeze(1).expand(-1, self.n_frames, -1, -1, -1)
        return images.contiguous()

    # ---- Detector contract --------------------------------------------------
    def forward(self, batch: dict) -> dict:
        device = next(self.parameters()).device
        imgs = self._stack(batch["image"].to(device, non_blocking=True))
        T = imgs.shape[1]
        targets = []
        for i in range(len(batch["boxes"])):
            if "boxes_t" in batch:
                per = [(_metric_to_pixel_boxes(self.grid, b, ig))
                       for b, ig in zip(batch["boxes_t"][i], batch["ignore_t"][i])]
            else:  # single-frame targets replicated (smoke/legacy path; no real DEst signal)
                per = [_metric_to_pixel_boxes(self.grid, batch["boxes"][i],
                                              batch["ignore"][i])] * T
            targets.append({"boxes_t": [p[0] for p in per],
                            "ids_t": [p[1] for p in per]})
        total, parts = self.net.loss(imgs, targets, self.loss_weights, device)
        return {"loss": total, **{k: float(v) for k, v in parts.items()}}

    @torch.no_grad()
    def predict(self, images, score_thr=None) -> List[Boxes]:
        device = next(self.parameters()).device
        imgs = self._stack(images.to(device, non_blocking=True))
        thr = self.score_thr if score_thr is None else score_thr
        dets = self.net.detect(imgs, score_thr=thr)
        return [self._to_boxes(d["boxes"], d["scores"]) for d in dets]

    @torch.no_grad()
    def predict_track(self, images, score_thr=None):
        """-> list(B) of (Boxes, dirs (m,T-1,2) metres) for the SIRA tracking stage."""
        device = next(self.parameters()).device
        imgs = self._stack(images.to(device, non_blocking=True))
        thr = self.score_thr if score_thr is None else score_thr
        dets = self.net.detect_track(imgs, score_thr=thr)
        out = []
        for d in dets:
            dirs = d.get("dirs")
            dirs_m = dirs * self.grid.resolution if dirs is not None else None
            out.append((self._to_boxes(d["boxes"], d["scores"]), dirs_m))
        return out
