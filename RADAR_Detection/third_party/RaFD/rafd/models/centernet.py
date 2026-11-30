"""CenterNet-style oriented detection head: encode / loss / decode."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gaussian import gaussian_radius, draw_umich_gaussian


class CenterHead(nn.Module):
    def __init__(self, in_ch=64, head_ch=64):
        super().__init__()

        def branch(out):
            return nn.Sequential(
                nn.Conv2d(in_ch, head_ch, 3, padding=1, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(head_ch, out, 1, bias=True),
            )

        self.hm = branch(1)     # heatmap logits
        self.reg = branch(2)    # center sub-pixel offset
        self.wh = branch(2)     # size (w, h) in feature pixels
        self.ori = branch(2)    # (cos theta, sin theta)
        self.hm[-1].bias.data.fill_(-2.19)   # focal-loss prior (~0.1)

    def forward(self, feat):
        return {
            "hm": self.hm(feat),
            "reg": self.reg(feat),
            "wh": self.wh(feat),
            "ori": self.ori(feat),
        }


def encode_targets(boxes_list, feat_size, stride, device):
    """boxes_list: list(B) of (N,5) tensors (crop coords). -> dense target dict."""
    B = len(boxes_list)
    Fs = feat_size
    hm = np.zeros((B, 1, Fs, Fs), dtype=np.float32)
    reg = np.zeros((B, 2, Fs, Fs), dtype=np.float32)
    wh = np.zeros((B, 2, Fs, Fs), dtype=np.float32)
    ori = np.zeros((B, 2, Fs, Fs), dtype=np.float32)
    mask = np.zeros((B, 1, Fs, Fs), dtype=np.float32)
    for b, boxes in enumerate(boxes_list):
        boxes = boxes.cpu().numpy() if torch.is_tensor(boxes) else boxes
        for cx, cy, w, h, theta in boxes:
            fx, fy = cx / stride, cy / stride
            fw, fh = w / stride, h / stride
            xi, yi = int(fx), int(fy)
            if not (0 <= xi < Fs and 0 <= yi < Fs):
                continue
            r = int(max(0, gaussian_radius((max(fh, 1), max(fw, 1)))))
            draw_umich_gaussian(hm[b, 0], (xi, yi), r)
            reg[b, :, yi, xi] = [fx - xi, fy - yi]
            wh[b, :, yi, xi] = [fw, fh]
            ori[b, :, yi, xi] = [np.cos(2 * theta), np.sin(2 * theta)]   # 180deg-invariant
            mask[b, 0, yi, xi] = 1.0
    t = lambda a: torch.from_numpy(a).to(device)
    return {"hm": t(hm), "reg": t(reg), "wh": t(wh), "ori": t(ori), "mask": t(mask)}


def focal_loss(pred, gt):
    """CenterNet penalty-reduced focal loss. pred: sigmoid probs, gt: gaussian heatmap."""
    pos = gt.eq(1).float()
    neg = gt.lt(1).float()
    neg_w = torch.pow(1 - gt, 4)
    pred = torch.clamp(pred, 1e-4, 1 - 1e-4)
    pos_loss = torch.log(pred) * torch.pow(1 - pred, 2) * pos
    neg_loss = torch.log(1 - pred) * torch.pow(pred, 2) * neg_w * neg
    npos = pos.sum()
    pos_loss = pos_loss.sum()
    neg_loss = neg_loss.sum()
    if npos == 0:
        return -neg_loss
    return -(pos_loss + neg_loss) / npos


def masked_l1(pred, target, mask):
    m = mask.expand_as(pred)
    return (torch.abs(pred - target) * m).sum() / (m.sum() + 1e-4)


def compute_loss(out, tgt, weights):
    hm = torch.sigmoid(out["hm"])
    l_hm = focal_loss(hm, tgt["hm"])
    l_reg = masked_l1(out["reg"], tgt["reg"], tgt["mask"])
    l_wh = masked_l1(out["wh"], tgt["wh"], tgt["mask"])
    l_ori = masked_l1(out["ori"], tgt["ori"], tgt["mask"])
    total = (weights["hm"] * l_hm + weights["reg"] * l_reg +
             weights["wh"] * l_wh + weights["ori"] * l_ori)
    return total, {"hm": l_hm.item(), "reg": l_reg.item(),
                   "wh": l_wh.item(), "ori": l_ori.item()}


def _nms(hm, k=3):
    pad = (k - 1) // 2
    hmax = F.max_pool2d(hm, k, stride=1, padding=pad)
    keep = (hmax == hm).float()
    return hm * keep


@torch.no_grad()
def decode(out, stride, K=100, score_thr=0.0):
    """-> list(B) of dict {boxes:(M,5) np, scores:(M,) np} in crop coords."""
    hm = _nms(torch.sigmoid(out["hm"]))
    B, _, H, W = hm.shape
    scores, inds = torch.topk(hm.view(B, -1), K)
    ys = (inds // W).float()
    xs = (inds % W).float()

    def gather(t):
        t = t.view(B, t.shape[1], -1)
        idx = inds.unsqueeze(1).expand(-1, t.shape[1], -1)
        return t.gather(2, idx)                     # [B,C,K]

    reg = gather(out["reg"])
    wh = gather(out["wh"])
    ori = gather(out["ori"])
    cx = (xs + reg[:, 0]) * stride
    cy = (ys + reg[:, 1]) * stride
    w = wh[:, 0] * stride
    h = wh[:, 1] * stride
    theta = 0.5 * torch.atan2(ori[:, 1], ori[:, 0])       # invert 2theta encoding
    w = w.clamp(min=0.0, max=4 * H * stride)
    h = h.clamp(min=0.0, max=4 * H * stride)
    boxes = torch.stack([cx, cy, w, h, theta], dim=-1)  # [B,K,5]
    boxes = torch.nan_to_num(boxes, nan=0.0, posinf=0.0, neginf=0.0)

    results = []
    for b in range(B):
        s = scores[b]
        keep = s > score_thr
        results.append({"boxes": boxes[b][keep].cpu().numpy(),
                        "scores": s[keep].cpu().numpy()})
    return results
