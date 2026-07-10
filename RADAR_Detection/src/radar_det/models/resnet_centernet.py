"""ResNetCenterNet — per-image CNN baseline for radar BEV detection.

Cartesian BEV image -> ResNet50/101 backbone -> transposed-conv decoder (stride 4)
-> CenterNet heads (heatmap, offset, size, orientation) -> oriented BEV Boxes.

Self-contained: backbone, decoder, heads, and the CenterNet target encoding / loss
/ decoding all live here behind the `Detector` interface (see base.py). Built so
swapping the backbone or adding a model means a new file, not a structural change.
"""
from __future__ import annotations
import math
from typing import List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from lidar_gt.boxes import Boxes
from ..data.bev import BevGrid
from .doppler_fusion import build_fusion
from .base import Detector

_RESNETS = {50: torchvision.models.resnet50, 101: torchvision.models.resnet101}


# ---- CenterNet gaussian utilities (standard Objects-as-Points implementation) ----
def _gaussian_radius(height: float, width: float, min_overlap: float = 0.7) -> float:
    # the three roots are the standard CenterNet radius bounds; a/b/c are the
    # quadratic coefficients for each case (kept verbatim for recognisability).
    a1, b1, c1 = 1, (height + width), width * height * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(max(b1 * b1 - 4 * a1 * c1, 0))) / (2 * a1)
    a2, b2, c2 = 4, 2 * (height + width), (1 - min_overlap) * width * height
    r2 = (b2 + math.sqrt(max(b2 * b2 - 4 * a2 * c2, 0))) / (2 * a2)
    a3, b3, c3 = 4 * min_overlap, -2 * min_overlap * (height + width), (min_overlap - 1) * width * height
    r3 = (b3 + math.sqrt(max(b3 * b3 - 4 * a3 * c3, 0))) / (2 * a3)
    return min(r1, r2, r3)


def _draw_gaussian(heatmap: np.ndarray, cx: int, cy: int, radius: int):
    """Draw an unnormalised 2D gaussian (peak 1) into `heatmap` at (cx, cy), max-merged."""
    radius = max(int(radius), 1)
    diameter = 2 * radius + 1
    sigma = diameter / 6.0
    offsets = np.arange(-radius, radius + 1)
    gaussian = np.exp(-(offsets[None] ** 2 + offsets[:, None] ** 2) / (2 * sigma * sigma))
    height, width = heatmap.shape
    left, right = min(cx, radius), min(width - cx, radius + 1)
    top, bottom = min(cy, radius), min(height - cy, radius + 1)
    region = heatmap[cy - top:cy + bottom, cx - left:cx + right]
    patch = gaussian[radius - top:radius + bottom, radius - left:radius + right]
    np.maximum(region, patch, out=region)


class _Encoder(nn.Module):
    """ResNet backbone (1-channel stem) + transposed-conv decoder to stride 4."""

    def __init__(self, depth: int = 50, pretrained: bool = True, out_ch: int = 64, in_channels: int = 1):
        super().__init__()
        backbone = _RESNETS[depth](pretrained=pretrained)
        stem_conv = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained:
            with torch.no_grad():  # reuse the pretrained stem for the power channel (channel 0)
                weight = backbone.conv1.weight                        # (64, 3, 7, 7)
                if in_channels == weight.shape[1]:
                    stem_conv.weight.copy_(weight)                    # 3ch: copy the RGB stem directly
                else:  # 1ch or 2ch: power(ch0) = summed RGB; any extra channel keeps its random init
                    stem_conv.weight[:, :1].copy_(weight.sum(dim=1, keepdim=True))
        # from scratch (pretrained False) keeps Conv2d's random (Kaiming) init on every channel
        self.stem = nn.Sequential(stem_conv, backbone.bn1, backbone.relu, backbone.maxpool)  # /4
        self.layer1, self.layer2 = backbone.layer1, backbone.layer2                          # /4, /8
        self.layer3, self.layer4 = backbone.layer3, backbone.layer4                          # /16, /32
        self.decoder = nn.Sequential(
            self._upsample(2048, 256), self._upsample(256, 128), self._upsample(128, out_ch)
        )
        self.out_ch = out_ch

    @staticmethod
    def _upsample(in_ch: int, out_ch: int) -> nn.Module:
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        feat = self.stem(image)
        feat = self.layer1(feat); feat = self.layer2(feat)
        feat = self.layer3(feat); feat = self.layer4(feat)
        return self.decoder(feat)  # (B, out_ch, H/4, W/4)


def _head(in_ch: int, out_ch: int, bias_fill: float = None) -> nn.Module:
    head = nn.Sequential(
        nn.Conv2d(in_ch, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, out_ch, 1)
    )
    if bias_fill is not None:
        head[-1].bias.data.fill_(bias_fill)
    return head


class ResNetCenterNet(Detector):
    def __init__(self, depth: int = 50, pretrained: bool = True, grid: BevGrid = None,
                 in_channels: int = 1, stride: int = 4, box_z: float = 0.0, box_h: float = 1.7,
                 score_thr: float = 0.3, max_det: int = 100, size_weight: float = 0.1,
                 doppler_fusion: str = None, doppler_ch: int = 0):
        super().__init__()
        self.grid = grid or BevGrid()
        self.stride = stride
        self.box_z, self.box_h = box_z, box_h
        self.score_thr, self.max_det, self.size_weight = score_thr, max_det, size_weight
        self.encoder = _Encoder(depth, pretrained, out_ch=64, in_channels=in_channels)
        feat_ch = self.encoder.out_ch
        self.heatmap_head = _head(feat_ch, 1, bias_fill=-2.19)  # focal-loss prior
        self.offset_head = _head(feat_ch, 2)
        self.size_head = _head(feat_ch, 2)
        self.orient_head = _head(feat_ch, 2)
        # optional doppler fusion (built last so encoder/head init stays == the power baseline)
        self.fusion = build_fusion(doppler_fusion, doppler_ch)

    # ---- forward maps -------------------------------------------------------
    def _forward_maps(self, images: torch.Tensor) -> dict:
        if self.fusion is not None:                 # power -> pristine encoder; doppler via fusion
            power, dopp = images[:, :1], images[:, 1:]
            feat = self.encoder(self.fusion.preprocess(power, dopp))
            feat = self.fusion.fuse(feat, dopp)
        else:                                        # legacy: 1-ch power or stem-stacked doppler
            feat = self.encoder(images)
        return {"heatmap": self.heatmap_head(feat), "offset": self.offset_head(feat),
                "size": self.size_head(feat), "orient": self.orient_head(feat)}

    # ---- target encoding ----------------------------------------------------
    def _encode(self, boxes_list, ignore_list, feat_h, feat_w, device) -> dict:
        batch_size = len(boxes_list)
        heatmap = np.zeros((batch_size, 1, feat_h, feat_w), np.float32)
        ignore_map = np.zeros((batch_size, 1, feat_h, feat_w), np.float32)
        offset = np.zeros((batch_size, 2, feat_h, feat_w), np.float32)
        size = np.zeros((batch_size, 2, feat_h, feat_w), np.float32)
        orient = np.zeros((batch_size, 2, feat_h, feat_w), np.float32)
        reg_mask = np.zeros((batch_size, 1, feat_h, feat_w), np.float32)
        metres_per_pixel = self.stride * self.grid.resolution
        for bi, (boxes, ignore) in enumerate(zip(boxes_list, ignore_list)):
            for i in range(len(boxes)):
                x, y, _, l, w, _, yaw = boxes.boxes[i]
                col, row = self.grid.metric_to_pixel(x, y)
                fx, fy = float(col) / self.stride, float(row) / self.stride
                cx, cy = int(fx), int(fy)
                if not (0 <= cx < feat_w and 0 <= cy < feat_h):
                    continue
                radius = _gaussian_radius(math.ceil(l / metres_per_pixel), math.ceil(w / metres_per_pixel))
                if ignore[i]:
                    _draw_gaussian(ignore_map[bi, 0], cx, cy, radius)  # excluded from neg loss
                    continue
                _draw_gaussian(heatmap[bi, 0], cx, cy, radius)
                offset[bi, :, cy, cx] = [fx - cx, fy - cy]
                size[bi, :, cy, cx] = [l, w]
                orient[bi, :, cy, cx] = [math.sin(yaw), math.cos(yaw)]
                reg_mask[bi, 0, cy, cx] = 1.0
        to_tensor = lambda array: torch.from_numpy(array).to(device)
        return {"heatmap": to_tensor(heatmap), "ignore": to_tensor(ignore_map),
                "offset": to_tensor(offset), "size": to_tensor(size),
                "orient": to_tensor(orient), "reg_mask": to_tensor(reg_mask)}

    # ---- decoding -----------------------------------------------------------
    def _decode(self, heatmap, offset, size, orient, score_thr=None) -> List[Boxes]:
        """heatmap: activated (B,1,Hf,Wf) probabilities -> list of Boxes (radar frame)."""
        score_thr = self.score_thr if score_thr is None else score_thr
        peaks = heatmap == F.max_pool2d(heatmap, 3, stride=1, padding=1)  # 3x3 peak NMS
        heatmap = heatmap * peaks
        results = []
        for bi in range(heatmap.shape[0]):
            rows, cols = torch.where(heatmap[bi, 0] >= score_thr)
            if len(cols) == 0:
                results.append(Boxes.empty()); continue
            scores = heatmap[bi, 0, rows, cols]
            if len(scores) > self.max_det:
                scores, top = scores.topk(self.max_det); rows, cols = rows[top], cols[top]
            fx = cols.float() + offset[bi, 0, rows, cols]
            fy = rows.float() + offset[bi, 1, rows, cols]
            col = (fx * self.stride).detach().cpu().numpy()
            row = (fy * self.stride).detach().cpu().numpy()
            x, y = self.grid.pixel_to_metric(col, row)
            l = size[bi, 0, rows, cols].detach().cpu().numpy()
            w = size[bi, 1, rows, cols].detach().cpu().numpy()
            yaw = torch.atan2(orient[bi, 0, rows, cols], orient[bi, 1, rows, cols]).detach().cpu().numpy()
            num = len(x)
            box_array = np.stack([x, y, np.full(num, self.box_z), l, w, np.full(num, self.box_h), yaw], 1)
            results.append(Boxes(box_array, scores=scores.detach().cpu().numpy(), labels=["Vehicle"] * num))
        return results

    # ---- losses -------------------------------------------------------------
    @staticmethod
    def _focal(pred, target, ignore):
        pred = pred.clamp(1e-6, 1 - 1e-6)
        positive = target.eq(1).float()
        negative = target.lt(1).float() * (1 - ignore)
        neg_weight = torch.pow(1 - target, 4)
        pos_loss = torch.log(pred) * torch.pow(1 - pred, 2) * positive
        neg_loss = torch.log(1 - pred) * torch.pow(pred, 2) * neg_weight * negative
        num_pos = positive.sum().clamp(min=1)
        return -(pos_loss.sum() + neg_loss.sum()) / num_pos

    @staticmethod
    def _reg_l1(pred, target, reg_mask):
        return F.l1_loss(pred * reg_mask, target * reg_mask, reduction="sum") / (reg_mask.sum().clamp(min=1) + 1e-4)

    # ---- Detector API -------------------------------------------------------
    def forward(self, batch: dict) -> dict:
        images = batch["image"].to(next(self.parameters()).device)
        maps = self._forward_maps(images)
        feat_h, feat_w = maps["heatmap"].shape[-2:]
        targets = self._encode(batch["boxes"], batch["ignore"], feat_h, feat_w, images.device)
        loss_heatmap = self._focal(torch.sigmoid(maps["heatmap"]), targets["heatmap"], targets["ignore"])
        loss_offset = self._reg_l1(maps["offset"], targets["offset"], targets["reg_mask"])
        loss_size = self.size_weight * self._reg_l1(maps["size"], targets["size"], targets["reg_mask"])
        loss_orient = self._reg_l1(maps["orient"], targets["orient"], targets["reg_mask"])
        aux = self.fusion.aux_loss() if self.fusion is not None else 0.0   # 0 for A/B/C; VAE-ready
        return {"loss": loss_heatmap + loss_offset + loss_size + loss_orient + aux,
                "heatmap": loss_heatmap, "offset": loss_offset,
                "size": loss_size, "orient": loss_orient}

    @torch.no_grad()
    def predict(self, images, score_thr=None) -> List[Boxes]:
        images = images.to(next(self.parameters()).device)
        maps = self._forward_maps(images)
        return self._decode(torch.sigmoid(maps["heatmap"]), maps["offset"],
                            maps["size"], maps["orient"], score_thr)
