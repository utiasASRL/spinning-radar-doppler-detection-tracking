"""Multi-frame RaFD detector.

Stages (flags): C1 temporal deformable attention across T frames; +feature enhancement (Swin);
+flow branch (BEV flow, supervised); +flow-guided propagation (reference points shifted by flow).
Reuses CenterFormer's heatmap-proposal + query-target machinery.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import ResNet34Backbone
from .attention import TemporalDeformAttn, DeformAttn, sample_features, pos_enc_2d
from .swin import FeatureEnhance
from .warp import warp_to_current
from .centernet import focal_loss, encode_targets as _dense_targets
from .centerformer import (peaks_from_hm, inject_gt_centers, assign_query_targets, _mlp)


class TemporalDecoderLayer(nn.Module):
    """Current frame gets a full deformable-attention path (== single-frame CenterFormer). History
    frames are added through a zero-init learnable gate, so at init multi-frame == single-frame."""
    def __init__(self, dim, n_heads=8, n_points=4, ffn=256, n_frames=4):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.cur_attn = DeformAttn(dim, n_heads, n_points)
        self.has_hist = n_frames > 1
        if self.has_hist:
            self.hist_attn = TemporalDeformAttn(dim, n_heads, n_points, n_frames - 1)
            self.gate = nn.Parameter(torch.zeros(1))
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn), nn.ReLU(inplace=True), nn.Linear(ffn, dim))
        self.norm3 = nn.LayerNorm(dim)

    def forward(self, q, refs, V, qpos):
        # refs [B,K,T,2]; V [B,T,C,H,W]; current frame is index T-1
        h = q + qpos
        a, _ = self.self_attn(h, h, q)
        q = self.norm1(q + a)
        cur = self.cur_attn(q + qpos, refs[:, :, -1, :], V[:, -1])
        if self.has_hist and V.shape[1] > 1:
            hist = self.hist_attn(q + qpos, refs[:, :, :-1, :], V[:, :-1])
            cur = cur + self.gate * hist
        q = self.norm2(q + cur)
        q = self.norm3(q + self.ffn(q))
        return q


class RaFD(nn.Module):
    def __init__(self, in_channels=1, feat_ch=64, stride=4, n_layers=3, n_heads=8, n_points=4,
                 K=100, n_frames=4, tau=1, use_enhance=False, use_flow=False, flow_guided=False,
                 ego_align=True, pretrained=False, flow_cost_res=32, flow_cross_layers=2,
                 flow_mode="costvol", flow_gate=False, flow_loss_norm="smooth_l1",
                 flow_temp=True, flow_detach=False):
        super().__init__()
        self.backbone = ResNet34Backbone(in_channels, out_ch=feat_ch, pretrained=pretrained)
        self.stride, self.K, self.n_frames = stride, K, n_frames
        self.use_enhance, self.use_flow, self.flow_guided = use_enhance, use_flow, flow_guided
        self.ego_align = ego_align
        # Gradient isolation: the flow branch still trains fully on L_flow at the paper's unit
        # weight (L = L_det + L_flow unchanged), but its gradient is stopped from reaching the
        # shared backbone, so a live flow loss cannot perturb detection. Forward pass (and thus
        # flow-guided propagation) is untouched.
        self.flow_detach = flow_detach
        # zero-init gate on the flow-guided reference shift: at init the history refs are unshifted
        # (== no-flow multi-frame), and flow-guidance ramps in as the flow head becomes trustworthy.
        self.flow_gate_on = flow_gate and flow_guided
        if self.flow_gate_on:
            self.flow_shift_gate = nn.Parameter(torch.zeros(1))
        if use_enhance:
            self.enhance = FeatureEnhance(feat_ch, window=32)
        if use_flow:
            from .flow import FlowBranch
            self.flow = FlowBranch(feat_ch, cost_res=flow_cost_res, cross_layers=flow_cross_layers,
                                   mode=flow_mode, loss_norm=flow_loss_norm, temp=flow_temp)
        self.hm_head = nn.Sequential(
            nn.Conv2d(feat_ch, feat_ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(feat_ch, 1, 1))
        self.hm_head[-1].bias.data.fill_(-2.19)
        self.layers = nn.ModuleList(
            [TemporalDecoderLayer(feat_ch, n_heads, n_points, n_frames=n_frames)
             for _ in range(n_layers)])
        self.head_off, self.head_size = _mlp(feat_ch, 2), _mlp(feat_ch, 2)
        self.head_ori, self.head_score = _mlp(feat_ch, 2), _mlp(feat_ch, 1)
        self.head_size[-1].bias.data.fill_(7.0)
        self.head_ori[-1].bias.data[:] = torch.tensor([1.0, 0.0])
        self.head_score[-1].bias.data.fill_(-2.19)

    def extract(self, imgs, poses):
        """imgs [B,T,1,H,W], poses [B,T,3] -> feature stack Vg [B,T,C,h,w], current Fcur, flow(optional)."""
        B, T = imgs.shape[:2]
        fb = self.backbone(imgs.flatten(0, 1))                     # [B*T,C,h,w] single batched call
        C, h, w = fb.shape[1:]
        feats = [fb.view(B, T, C, h, w)[:, t] for t in range(T)]
        if self.use_enhance:
            feats = [self.enhance(f) for f in feats]
        flow = None
        if self.use_flow:
            ff = [f.detach() for f in feats] if self.flow_detach else feats
            flow = self.flow(ff, poses)                          # list of (t->t-1) flows or dict
        if self.ego_align and poses is not None:
            feats = [warp_to_current(feats[t], poses[:, t]) if t < T - 1 else feats[t]
                     for t in range(T)]
        V = torch.stack(feats, dim=1)                              # [B,T,C,h,w]
        return V, feats[-1], flow

    def _decode_queries(self, V, Fcur, centers, flow=None):
        B, T, C, H, W = V.shape
        ref0 = centers / torch.tensor([W, H], device=V.device, dtype=V.dtype)   # [B,K,2]
        refs = ref0[:, :, None, :].expand(B, centers.shape[1], T, 2).contiguous()
        if self.flow_guided and flow is not None:
            refs = self._shift_refs_by_flow(ref0, flow, T, H, W)
        q = sample_features(Fcur, ref0)
        qpos = pos_enc_2d(ref0, C)
        for layer in self.layers:
            q = layer(q, refs, V, qpos)
        return q

    def _shift_refs_by_flow(self, ref0, flow, T, H, W):
        """Per-frame reference points: refs[:,:,t] = current center + accumulated flow(current->t).
        flow[i] is the BEV flow (px) mapping frame i+1 -> frame i. Current frame is index T-1."""
        norm = torch.tensor([W, H], device=ref0.device, dtype=ref0.dtype)
        g = self.flow_shift_gate if self.flow_gate_on else 1.0
        refs = [None] * T
        refs[T - 1] = ref0
        acc = ref0
        for t in range(T - 2, -1, -1):
            f = flow[t]                                           # [B,2,H,W] maps t+1 -> t (px)
            fv = F.grid_sample(f, (2 * acc - 1).unsqueeze(2), align_corners=False,
                               padding_mode="border").squeeze(-1).permute(0, 2, 1)   # [B,K,2]
            acc = acc + g * fv / norm
            refs[t] = acc
        return torch.stack(refs, dim=2)                          # [B,K,T,2]

    def forward(self, imgs, poses):
        V, Fcur, flow = self.extract(imgs, poses)
        hm = self.hm_head(Fcur)
        return {"hm": hm, "V": V, "Fcur": Fcur, "flow": flow}

    # ---- unified interface ----
    def _poses(self, targets, device):
        if "pose" in targets[0]:
            return torch.stack([t["pose"] for t in targets]).to(device)
        return None

    def loss(self, imgs, targets, weights, device):
        poses = self._poses(targets, device)
        boxes_list = [t["boxes"] for t in targets]
        V, Fcur, flow = self.extract(imgs, poses)
        hm_logits = self.hm_head(Fcur)
        B, _, H, W = hm_logits.shape
        stride = self.stride
        dense = _dense_targets(boxes_list, H, stride, device)
        l_hm = focal_loss(torch.sigmoid(hm_logits), dense["hm"])
        centers, scores = peaks_from_hm(hm_logits.detach(), self.K)
        centers = inject_gt_centers(centers, scores, boxes_list, stride, H, W)
        tgt = assign_query_targets(centers, boxes_list, stride)
        q = self._decode_queries(V, Fcur, centers, flow)
        pred = {"off": self.head_off(q), "size": self.head_size(q),
                "ori": self.head_ori(q), "score": self.head_score(q).squeeze(-1)}
        pos = tgt["pos"]; denom = pos.sum().clamp(min=1)
        l_off = (F.l1_loss(pred["off"], tgt["off"], reduction="none").sum(-1) * pos).sum() / denom
        l_sz = (F.l1_loss(pred["size"], tgt["size"], reduction="none").sum(-1) * pos).sum() / denom
        l_ori = (F.l1_loss(pred["ori"], tgt["ori"], reduction="none").sum(-1) * pos).sum() / denom
        l_score = F.binary_cross_entropy_with_logits(pred["score"], pos)
        total = (weights["hm"] * l_hm + weights["score"] * l_score +
                 weights["reg"] * l_off + weights["wh"] * l_sz + weights["ori"] * l_ori)
        parts = {"hm": l_hm.item(), "score": l_score.item(), "reg": l_off.item(),
                 "wh": l_sz.item(), "ori": l_ori.item()}
        if self.use_flow and flow is not None:
            l_flow = self.flow.loss(flow, targets, stride, H, device)
            total = total + weights.get("flow", 1.0) * l_flow
            parts["flow"] = float(l_flow)
        return total, parts

    @torch.no_grad()
    def detect(self, imgs, targets=None, score_thr=0.1, K=None):
        poses = self._poses(targets, device=imgs.device) if targets is not None else None
        V, Fcur, flow = self.extract(imgs, poses)
        hm_logits = self.hm_head(Fcur)
        stride = self.stride
        centers, peak_s = peaks_from_hm(hm_logits, self.K)
        q = self._decode_queries(V, Fcur, centers, flow)
        off, size = self.head_off(q), self.head_size(q)
        ori, sc = self.head_ori(q), self.head_score(q).squeeze(-1)
        qx, qy = centers[..., 0], centers[..., 1]
        cx = (qx + off[..., 0]) * stride
        cy = (qy + off[..., 1]) * stride
        w = size[..., 0].clamp(min=0) * stride
        h = size[..., 1].clamp(min=0) * stride
        theta = 0.5 * torch.atan2(ori[..., 1], ori[..., 0])
        score = torch.sqrt(peak_s.clamp(min=0) * torch.sigmoid(sc).clamp(min=0))
        boxes = torch.nan_to_num(torch.stack([cx, cy, w, h, theta], -1))
        res = []
        for b in range(boxes.shape[0]):
            keep = score[b] > score_thr
            res.append({"boxes": boxes[b][keep].cpu().numpy(),
                        "scores": score[b][keep].cpu().numpy()})
        return res
