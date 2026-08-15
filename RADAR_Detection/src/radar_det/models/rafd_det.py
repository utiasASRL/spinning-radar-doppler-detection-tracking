"""RaFD (arXiv:2509.16261) as a radar_det Detector, trained from scratch on Boreas RT.

Wraps the reproduction in third_party/RaFD. The network is used unmodified; this file is purely
the boundary adapter between radar_det's metric, radar-frame world and RaFD's BEV-pixel world:

  radar_det Boxes (x,y,z,l,w,h,yaw) metres, radar frame   <->   RaFD (cx,cy,w,h,theta) pixels

Conventions (verified against data/bev.py and third_party/RaFD/rafd/data/geometry.py):
  * BevGrid: col = center + y/res, row = center - x/res  (x forward, y left).
  * RaFD box_to_corners rotates local (+-w/2, +-h/2) by R(theta), so `w` is the extent ALONG
    theta and `h` is perpendicular. Hence w_px = l/res (length) and h_px = w/res (width).
  * A heading yaw maps to image direction (d_col, d_row) = (sin yaw, -cos yaw), so
    theta = yaw - pi/2, and inversely yaw = theta + pi/2.

Boreas specifics: input is the [0,1] power BEV at the configured grid (production: +-75.2 m at
1024 px), trained FROM SCRATCH (no RADIATE checkpoint). MS3D "ignore" boxes are dropped from the
targets rather than down-weighted — RaFD's loss has no ignore channel.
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

_RAFD_ROOT = Path(__file__).resolve().parents[3] / "third_party" / "RaFD"
if str(_RAFD_ROOT) not in sys.path:
    sys.path.insert(0, str(_RAFD_ROOT))


class RaFDDetector(Detector):
    def __init__(self, grid: BevGrid = None, in_channels: int = 1, n_frames: int = 4, tau: int = 1,
                 stride: int = 4, n_layers: int = 2, n_heads: int = 1, topk: int = 200,
                 flow_cost_res: int = 64, flow_cross_layers: int = 2, flow_mode: str = "costvol",
                 flow_temp: bool = True, flow_loss_norm: str = "l1", use_enhance: bool = True,
                 use_flow: bool = True, flow_guided: bool = True, pretrained: bool = False,
                 score_thr: float = 0.3, box_z: float = 0.0, box_h: float = 1.7,
                 loss_weights: dict = None, zero_init_extra: bool = False):
        super().__init__()
        from rafd.models.rafd import RaFD

        self.grid = grid or BevGrid()
        self.n_frames, self.tau, self.stride = int(n_frames), int(tau), int(stride)
        self.score_thr, self.box_z, self.box_h = score_thr, box_z, box_h
        # zero_init_extra: build the net 1-ch (so pretrained conv1 adaptation applies), then
        # widen conv1 with ZERO weights for the extra channels — at init the model is exactly
        # the power-only baseline and is invariant to the extra channels (identity-init concat;
        # plain multi-channel builds get a fully random conv1, losing pretrained weights).
        build_ch = 1 if (zero_init_extra and in_channels > 1) else in_channels
        # ego_align stays off: we deliberately feed no pose to RaFD (see project notes), so the
        # flow branch learns motion from radar appearance alone.
        self.net = RaFD(in_channels=build_ch, stride=stride, n_layers=n_layers,
                        n_heads=n_heads, K=topk, n_frames=n_frames, tau=tau,
                        use_enhance=use_enhance, use_flow=use_flow, flow_guided=flow_guided,
                        ego_align=False, pretrained=pretrained,
                        flow_cost_res=flow_cost_res, flow_cross_layers=flow_cross_layers,
                        flow_mode=flow_mode, flow_loss_norm=flow_loss_norm, flow_temp=flow_temp)
        if build_ch != in_channels:
            self._widen_conv1(in_channels)
        self.loss_weights = loss_weights or {"hm": 1.0, "score": 1.0, "reg": 1.0,
                                             "wh": 0.1, "ori": 1.0, "flow": 1.0}

    def _widen_conv1(self, in_channels: int):
        """Widen the backbone's first conv from 1 to `in_channels` inputs, zero-filling the
        new channel weights (channel 0 keeps the 1-ch/pretrained weights)."""
        import torch.nn as nn
        old = self.net.backbone.stem[0]
        new = nn.Conv2d(in_channels, old.out_channels, kernel_size=old.kernel_size,
                        stride=old.stride, padding=old.padding, bias=False)
        with torch.no_grad():
            new.weight.zero_()
            new.weight[:, :1].copy_(old.weight)
        self.net.backbone.stem[0] = new

    # ---- conversions --------------------------------------------------------
    def _to_pixel_boxes(self, boxes: Boxes, ignore=None) -> torch.Tensor:
        """radar-frame Boxes -> (N,5) [cx,cy,w,h,theta] BEV pixels; ignored boxes dropped."""
        if len(boxes) == 0:
            return torch.zeros(0, 5, dtype=torch.float32)
        keep = np.ones(len(boxes), dtype=bool) if ignore is None else ~np.asarray(ignore, dtype=bool)
        arr = boxes.boxes[keep]
        if len(arr) == 0:
            return torch.zeros(0, 5, dtype=torch.float32)
        col, row = self.grid.metric_to_pixel(arr[:, 0], arr[:, 1])
        out = np.stack([col, row,
                        arr[:, 3] / self.grid.resolution,      # l (along heading) -> w_px
                        arr[:, 4] / self.grid.resolution,      # w (perpendicular) -> h_px
                        arr[:, 6] - math.pi / 2.0], axis=1)    # yaw -> image-plane theta
        return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32))

    def _to_boxes(self, pix: np.ndarray, scores: np.ndarray) -> Boxes:
        """(N,5) [cx,cy,w,h,theta] BEV pixels -> radar-frame Boxes."""
        if len(pix) == 0:
            return Boxes.empty()
        x, y = self.grid.pixel_to_metric(pix[:, 0], pix[:, 1])
        n = len(x)
        arr = np.stack([x, y, np.full(n, self.box_z),
                        pix[:, 2] * self.grid.resolution,      # w_px -> l
                        pix[:, 3] * self.grid.resolution,      # h_px -> w
                        np.full(n, self.box_h),
                        pix[:, 4] + math.pi / 2.0], axis=1)    # theta -> yaw
        return Boxes(arr, scores=np.asarray(scores, dtype=np.float64), labels=["Vehicle"] * n)

    def _stack(self, images: torch.Tensor) -> torch.Tensor:
        """Accept (B,C,H,W) or (B,T,C,H,W); RaFD always wants a frame dim."""
        if images.dim() == 4:
            images = images.unsqueeze(1).expand(-1, self.n_frames, -1, -1, -1)
        return images.contiguous()

    # ---- Detector contract --------------------------------------------------
    def forward(self, batch: dict) -> dict:
        device = next(self.parameters()).device
        imgs = self._stack(batch["image"].to(device, non_blocking=True))
        flow_pairs = batch.get("flow_pairs")
        targets = []
        for i, boxes in enumerate(batch["boxes"]):
            tgt = {"boxes": self._to_pixel_boxes(boxes, batch["ignore"][i])}
            if flow_pairs is not None:
                tgt["flow_pairs"] = flow_pairs[i]
            targets.append(tgt)
        total, parts = self.net.loss(imgs, targets, self.loss_weights, device)
        return {"loss": total, **{k: float(v) for k, v in parts.items()}}

    @torch.no_grad()
    def predict(self, images, score_thr=None) -> List[Boxes]:
        device = next(self.parameters()).device
        imgs = self._stack(images.to(device, non_blocking=True))
        thr = self.score_thr if score_thr is None else score_thr
        dets = self.net.detect(imgs, targets=None, score_thr=thr)
        return [self._to_boxes(d["boxes"], d["scores"]) for d in dets]
