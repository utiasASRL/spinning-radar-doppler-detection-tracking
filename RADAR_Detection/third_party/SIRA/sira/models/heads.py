"""CenterPoint-style decoder heads + losses (SIRA Eq 15, 20-24) + decode.

Faithful-to-paper differences from rafd.models.centernet: single-theta orientation
(sin, cos) — no 180-deg-invariant 2theta trick — and smooth-L1 on the residual NORM.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rafd.models.gaussian import gaussian_radius, draw_umich_gaussian
from rafd.models.centernet import focal_loss, _nms


class DetHeads(nn.Module):
    def __init__(self, C=64, head_ch=64):
        super().__init__()

        def branch(out):
            return nn.Sequential(
                nn.Conv2d(C, head_ch, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(head_ch, out, 1))

        self.hm = branch(1)
        self.wh = branch(2)     # (w, h) in feature px
        self.ori = branch(2)    # (sin theta, cos theta)
        self.reg = branch(2)    # sub-cell center offset (Eq 24)
        self.hm[-1].bias.data.fill_(-2.19)

    def forward(self, feat):
        return {"hm": self.hm(feat), "wh": self.wh(feat),
                "ori": self.ori(feat), "reg": self.reg(feat)}


def encode_targets(boxes_list, feat_size, stride, device):
    """boxes_list: list(N) of (n,5) crop-coord boxes -> dense targets + mask."""
    N, Fs = len(boxes_list), feat_size
    hm = np.zeros((N, 1, Fs, Fs), dtype=np.float32)
    reg = np.zeros((N, 2, Fs, Fs), dtype=np.float32)
    wh = np.zeros((N, 2, Fs, Fs), dtype=np.float32)
    ori = np.zeros((N, 2, Fs, Fs), dtype=np.float32)
    mask = np.zeros((N, 1, Fs, Fs), dtype=np.float32)
    for b, boxes in enumerate(boxes_list):
        boxes = boxes.cpu().numpy() if torch.is_tensor(boxes) else boxes
        for cx, cy, w, h, theta in boxes:
            fx, fy = cx / stride, cy / stride
            xi, yi = int(fx), int(fy)
            if not (0 <= xi < Fs and 0 <= yi < Fs):
                continue
            fw, fh = w / stride, h / stride
            r = int(max(0, gaussian_radius((max(fh, 1), max(fw, 1)))))
            draw_umich_gaussian(hm[b, 0], (xi, yi), r)
            reg[b, :, yi, xi] = [fx - xi, fy - yi]
            wh[b, :, yi, xi] = [fw, fh]
            ori[b, :, yi, xi] = [np.sin(theta), np.cos(theta)]
            mask[b, 0, yi, xi] = 1.0
    t = lambda a: torch.from_numpy(a).to(device)
    return {"hm": t(hm), "reg": t(reg), "wh": t(wh), "ori": t(ori), "mask": t(mask)}


def _sl1_norm(pred, target, mask):
    """Smooth-L1 of the channelwise residual L2 norm at masked cells, mean over GTs."""
    m = mask[:, 0]
    n = torch.norm(pred - target, dim=1) * m
    loss = torch.where(n < 1.0, 0.5 * n * n, n - 0.5) * m
    return loss.sum() / mask.sum().clamp(min=1.0)


def detection_loss(out, prehm_logits, boxes_list, stride, weights):
    """out: dense head maps [N,*,h,w]; prehm_logits [N,1,h,w]; boxes_list len N."""
    Fs = out["hm"].shape[-1]
    tgt = encode_targets(boxes_list, Fs, stride, out["hm"].device)
    l_hm = focal_loss(torch.sigmoid(out["hm"]), tgt["hm"])
    l_pre = focal_loss(torch.sigmoid(prehm_logits), tgt["hm"])
    l_wh = _sl1_norm(out["wh"], tgt["wh"], tgt["mask"])
    l_ori = _sl1_norm(out["ori"], tgt["ori"], tgt["mask"])
    l_reg = _sl1_norm(out["reg"], tgt["reg"], tgt["mask"])
    total = (weights.get("hm", 1.0) * l_hm + weights.get("prehm", 1.0) * l_pre +
             weights.get("wh", 1.0) * l_wh + weights.get("ori", 1.0) * l_ori +
             weights.get("reg", 1.0) * l_reg)
    parts = {"hm": l_hm.item(), "prehm": l_pre.item(), "wh": l_wh.item(),
             "ori": l_ori.item(), "reg": l_reg.item()}
    return total, parts


@torch.no_grad()
def decode(out, stride, K=8, score_thr=0.0):
    """Top-K heatmap peaks -> list(N) of {boxes:(m,5), scores:(m,)} in crop coords."""
    hm = _nms(torch.sigmoid(out["hm"]))
    N, _, H, W = hm.shape
    scores, inds = torch.topk(hm.view(N, -1), K)
    ys = (inds // W).float()
    xs = (inds % W).float()

    def gather(t):
        t = t.view(N, t.shape[1], -1)
        return t.gather(2, inds.unsqueeze(1).expand(-1, t.shape[1], -1))

    reg, wh, ori = gather(out["reg"]), gather(out["wh"]), gather(out["ori"])
    cx = (xs + reg[:, 0]) * stride
    cy = (ys + reg[:, 1]) * stride
    w = (wh[:, 0] * stride).clamp(min=0.0, max=4 * H * stride)
    h = (wh[:, 1] * stride).clamp(min=0.0, max=4 * H * stride)
    theta = torch.atan2(ori[:, 0], ori[:, 1])
    boxes = torch.nan_to_num(torch.stack([cx, cy, w, h, theta], -1))
    res = []
    for b in range(N):
        keep = scores[b] > score_thr
        res.append({"boxes": boxes[b][keep].cpu().numpy(),
                    "scores": scores[b][keep].cpu().numpy()})
    return res
