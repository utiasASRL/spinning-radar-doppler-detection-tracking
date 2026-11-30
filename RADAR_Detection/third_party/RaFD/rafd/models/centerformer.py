"""CenterFormer-style head: heatmap proposals + deformable-attention decoder + query heads."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import ResNet34Backbone
from .attention import DeformAttn, sample_features, pos_enc_2d
from .centernet import focal_loss, encode_targets as _dense_targets, _nms
from .gaussian import gaussian_radius, draw_umich_gaussian


class DecoderLayer(nn.Module):
    def __init__(self, dim, n_heads=8, n_points=4, ffn=256):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.cross_attn = DeformAttn(dim, n_heads, n_points)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn), nn.ReLU(inplace=True), nn.Linear(ffn, dim))
        self.norm3 = nn.LayerNorm(dim)

    def forward(self, q, ref, V, qpos):
        h = q + qpos
        a, _ = self.self_attn(h, h, q)
        q = self.norm1(q + a)
        q = self.norm2(q + self.cross_attn(q + qpos, ref, V))
        q = self.norm3(q + self.ffn(q))
        return q


def _mlp(dim, out):
    return nn.Sequential(nn.Linear(dim, dim), nn.ReLU(inplace=True), nn.Linear(dim, out))


class CenterFormer(nn.Module):
    def __init__(self, in_channels=1, feat_ch=64, stride=4, n_layers=3,
                 n_heads=8, n_points=4, K=100, pretrained=False):
        super().__init__()
        self.backbone = ResNet34Backbone(in_channels, out_ch=feat_ch, pretrained=pretrained,
                                         out_stride=stride)
        self.stride, self.K = stride, K
        self.hm_head = nn.Sequential(
            nn.Conv2d(feat_ch, feat_ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(feat_ch, 1, 1))
        self.hm_head[-1].bias.data.fill_(-2.19)
        self.layers = nn.ModuleList(
            [DecoderLayer(feat_ch, n_heads, n_points) for _ in range(n_layers)])
        self.head_off = _mlp(feat_ch, 2)
        self.head_size = _mlp(feat_ch, 2)
        self.head_ori = _mlp(feat_ch, 2)
        self.head_score = _mlp(feat_ch, 1)
        # sensible priors so large-magnitude regressions start near target (fast convergence)
        self.head_size[-1].bias.data.fill_(7.0)      # ~typical vehicle size in feature px
        self.head_ori[-1].bias.data[:] = torch.tensor([1.0, 0.0])   # heading cos=1, sin=0
        self.head_score[-1].bias.data.fill_(-2.19)   # focal objectness prior

    def feats(self, imgs):
        return self.backbone(imgs[:, -1])                 # [B,C,H,W]

    def query_forward(self, Fmap, centers):
        """centers: [B,K,2] float feature coords (x,y). -> per-query preds dict."""
        B, C, H, W = Fmap.shape
        ref = centers / torch.tensor([W, H], device=Fmap.device, dtype=Fmap.dtype)
        q = sample_features(Fmap, ref)                    # [B,K,C]
        qpos = pos_enc_2d(ref, C)
        for layer in self.layers:
            q = layer(q, ref, Fmap, qpos)
        return {"off": self.head_off(q), "size": self.head_size(q),
                "ori": self.head_ori(q), "score": self.head_score(q).squeeze(-1)}

    def forward(self, imgs):
        Fmap = self.feats(imgs)
        return {"hm": self.hm_head(Fmap), "feat": Fmap}

    def loss(self, imgs, targets, weights, device):
        boxes_list = [t["boxes"] for t in targets]
        return compute_loss_cf(self, imgs, boxes_list, weights, device)

    def detect(self, imgs, targets=None, score_thr=0.1, K=None):
        return decode_cf(self, imgs, score_thr=score_thr)


# ---------- query center selection ----------

def peaks_from_hm(hm_logits, K):
    """-> centers [B,K,2] float feature coords, scores [B,K]."""
    hm = _nms(torch.sigmoid(hm_logits))
    B, _, H, W = hm.shape
    scores, inds = torch.topk(hm.view(B, -1), K)
    xs = (inds % W).float()
    ys = (inds // W).float()
    return torch.stack([xs, ys], -1), scores


def inject_gt_centers(centers, scores, gt_boxes_list, stride, H, W):
    """Ensure every GT center cell is among the K query centers (training-only).
    Vectorized: GT cells occupy the first slots (replacing the highest-score peaks), remaining
    slots keep predicted peaks -> guarantees positive-query supervision for every GT."""
    B, K, _ = centers.shape
    out = centers.clone()
    for b, boxes in enumerate(gt_boxes_list):
        if len(boxes) == 0:
            continue
        g = (boxes[:, :2].to(centers.device) / stride).floor()          # [N,2]
        keep = (g[:, 0] >= 0) & (g[:, 0] < W) & (g[:, 1] >= 0) & (g[:, 1] < H)
        g = g[keep]
        n = min(g.shape[0], K)
        if n:
            out[b, :n] = g[:n]
    return out


def assign_query_targets(centers, gt_boxes_list, stride):
    """For each query cell, match to a GT in the same cell. -> dense target tensors.
    Vectorized per sample (K x N cell-equality), no Python query loop."""
    B, K, _ = centers.shape
    device = centers.device
    off = torch.zeros(B, K, 2, device=device)
    size = torch.zeros(B, K, 2, device=device)
    ori = torch.zeros(B, K, 2, device=device)
    pos = torch.zeros(B, K, device=device)
    qcell = centers.floor()                                     # [B,K,2]
    for b, boxes in enumerate(gt_boxes_list):
        if len(boxes) == 0:
            continue
        boxes = boxes.to(device)
        gcx, gcy = boxes[:, 0] / stride, boxes[:, 1] / stride
        gcellx, gcelly = gcx.floor(), gcy.floor()               # [N]
        qx, qy = qcell[b, :, 0], qcell[b, :, 1]                  # [K]
        match = (qx[:, None] == gcellx[None, :]) & (qy[:, None] == gcelly[None, :])  # [K,N]
        has = match.any(1)
        n = match.float().argmax(1)                             # first matching GT per query
        pos[b] = has.float()
        off[b] = torch.stack([gcx[n] - qx, gcy[n] - qy], -1)
        size[b] = boxes[n, 2:4] / stride
        th2 = 2 * boxes[n, 4]                                       # 180deg-invariant orientation
        ori[b] = torch.stack([torch.cos(th2), torch.sin(th2)], -1)
    return {"off": off, "size": size, "ori": ori, "pos": pos}


# ---------- loss & decode ----------

def compute_loss_cf(model, imgs, gt_boxes_list, weights, device):
    out = model(imgs)
    Fmap, hm_logits = out["feat"], out["hm"]
    B, _, H, W = hm_logits.shape
    stride = model.stride
    dense = _dense_targets(gt_boxes_list, H, stride, device)    # for heatmap focal
    l_hm = focal_loss(torch.sigmoid(hm_logits), dense["hm"])

    centers, scores = peaks_from_hm(hm_logits.detach(), model.K)
    centers = inject_gt_centers(centers, scores, gt_boxes_list, stride, H, W)
    tgt = assign_query_targets(centers, gt_boxes_list, stride)
    pred = model.query_forward(Fmap, centers)

    pos = tgt["pos"]
    denom = pos.sum().clamp(min=1)
    l_off = (F.l1_loss(pred["off"], tgt["off"], reduction="none").sum(-1) * pos).sum() / denom
    l_sz = (F.l1_loss(pred["size"], tgt["size"], reduction="none").sum(-1) * pos).sum() / denom
    l_ori = (F.l1_loss(pred["ori"], tgt["ori"], reduction="none").sum(-1) * pos).sum() / denom
    l_score = F.binary_cross_entropy_with_logits(pred["score"], pos)

    total = (weights["hm"] * l_hm + weights["score"] * l_score +
             weights["reg"] * l_off + weights["wh"] * l_sz + weights["ori"] * l_ori)
    parts = {"hm": l_hm.item(), "score": l_score.item(), "reg": l_off.item(),
             "wh": l_sz.item(), "ori": l_ori.item()}
    return total, parts


@torch.no_grad()
def decode_cf(model, imgs, score_thr=0.1):
    out = model(imgs)
    Fmap, hm_logits = out["feat"], out["hm"]
    stride = model.stride
    centers, peak_s = peaks_from_hm(hm_logits, model.K)
    pred = model.query_forward(Fmap, centers)
    qx, qy = centers[..., 0], centers[..., 1]
    cx = (qx + pred["off"][..., 0]) * stride
    cy = (qy + pred["off"][..., 1]) * stride
    w = (pred["size"][..., 0].clamp(min=0)) * stride
    h = (pred["size"][..., 1].clamp(min=0)) * stride
    theta = 0.5 * torch.atan2(pred["ori"][..., 1], pred["ori"][..., 0])
    score = torch.sqrt(peak_s.clamp(min=0) * torch.sigmoid(pred["score"]).clamp(min=0))
    boxes = torch.nan_to_num(torch.stack([cx, cy, w, h, theta], -1))
    B = boxes.shape[0]
    res = []
    for b in range(B):
        keep = score[b] > score_thr
        res.append({"boxes": boxes[b][keep].cpu().numpy(),
                    "scores": score[b][keep].cpu().numpy()})
    return res
