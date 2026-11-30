"""BEV flow estimation branch (RaFD).

Encode per-frame features -> (optional cross-attention refine) -> 4D cost volume by feature
similarity -> expected-coordinate flow  V = expected_match_coord - coord  (maps t -> t-tau).
Supervised by GT object flow (track displacement), rendered over Gaussian regions.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gaussian import gaussian_radius, draw_umich_gaussian


class FlowBranch(nn.Module):
    def __init__(self, dim, cost_res=32, cross_layers=2, mode="costvol", loss_norm="smooth_l1",
                 temp=True):
        super().__init__()
        d = dim // 2
        self.mode = mode
        self.loss_norm = loss_norm
        # Softmaxing raw cosine similarity (range [-1,1]) over HW=cost_res^2 candidates is almost
        # uniform: measured max weight was only 1.82x uniform, spread over 88% of the image, so the
        # expected coordinate collapses to the image centroid and V=G-G*softmax(C) becomes a
        # near-constant field that cannot express motion (EPE stuck ~9; couldn't overfit 1 batch).
        # Fix = learnable logit scale on the cosine logits (CLIP recipe). The paper states the
        # 4D cost volume and V=G-G*softmax(C) but never a temperature, so this is paper-silent.
        self.use_temp = temp and mode == "costvol"
        if self.use_temp:
            self.logit_scale = nn.Parameter(torch.tensor(float(np.log(1 / 0.07))))  # ~14.3 at init
        self.enc = nn.Sequential(
            nn.Conv2d(dim, d, 3, padding=1, bias=False), nn.BatchNorm2d(d), nn.ReLU(inplace=True),
            nn.Conv2d(d, d, 3, padding=1, bias=False), nn.BatchNorm2d(d), nn.ReLU(inplace=True))
        self.cost_res = cost_res
        self.d = d
        if mode == "conv":
            # direct flow regression from concatenated encoded features (converges on radar)
            self.reg = nn.Sequential(
                nn.Conv2d(2 * d, dim, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(dim, dim, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(dim, 2, 1))
        else:
            self.cross = nn.ModuleList(
                [nn.MultiheadAttention(d, 1, batch_first=True) for _ in range(cross_layers)])

    def _coords(self, r, device, dtype):
        ys, xs = torch.meshgrid(torch.arange(r, device=device, dtype=dtype),
                                torch.arange(r, device=device, dtype=dtype), indexing="ij")
        return torch.stack([xs.reshape(-1), ys.reshape(-1)], -1)      # [r*r, 2] (x,y)

    def _pair_flow(self, E_cur, E_prev):
        """E_* [B,d,r,r] -> flow [B,2,r,r] (px at cost_res) mapping cur -> prev."""
        B, d, r, _ = E_cur.shape
        cur = E_cur.flatten(2).transpose(1, 2)                        # [B,HW,d]
        prev = E_prev.flatten(2).transpose(1, 2)
        for attn in self.cross:
            cur = cur + attn(cur, prev, prev)[0]
        cur = F.normalize(cur, dim=-1)
        prevn = F.normalize(prev, dim=-1)
        cost = torch.bmm(cur, prevn.transpose(1, 2))                  # [B,HW,HW]
        if self.use_temp:
            cost = cost * self.logit_scale.exp().clamp(max=100.0)     # sharpen: cosine -> peaked
        w = torch.softmax(cost, dim=2)
        coords = self._coords(r, E_cur.device, E_cur.dtype)          # [HW,2]
        expected = torch.bmm(w, coords.unsqueeze(0).expand(B, -1, -1))  # [B,HW,2]
        flow = (expected - coords.unsqueeze(0)).transpose(1, 2).view(B, 2, r, r)
        return flow

    def forward(self, feats, poses=None):
        """feats: list of T [B,C,H,W]. -> list of T-1 flows [B,2,H,W] (px at feature res),
        flow[t] maps frame t+1 -> frame t."""
        T = len(feats)
        H = feats[0].shape[-1]
        if self.mode == "conv":
            E = [self.enc(f) for f in feats]                         # at feature res H
            return [self.reg(torch.cat([E[t + 1], E[t]], dim=1)) for t in range(T - 1)]
        r = self.cost_res
        E = [F.interpolate(self.enc(f), size=(r, r), mode="bilinear", align_corners=False)
             for f in feats]
        flows = []
        for t in range(T - 1):
            fl = self._pair_flow(E[t + 1], E[t])                     # cur=t+1, prev=t
            fl = F.interpolate(fl, size=(H, H), mode="bilinear", align_corners=False) * (H / r)
            flows.append(fl)
        return flows

    def loss(self, flows, targets, stride, H, device):
        """Supervise the most-recent pair (flow[-1]) with GT object flow (track displacement)."""
        r = H
        gt = torch.zeros(len(targets), 2, r, r, device=device)
        mask = torch.zeros(len(targets), 1, r, r, device=device)
        for b, tg in enumerate(targets):
            fp = tg.get("flow_pairs")
            if fp is None or len(fp) == 0:
                continue
            fp = fp.numpy()
            gmap = np.zeros((2, r, r), dtype=np.float32)
            mmap = np.zeros((r, r), dtype=np.float32)
            for cx, cy, px, py in fp:
                fx, fy = cx / stride, cy / stride
                xi, yi = int(fx), int(fy)
                if not (0 <= xi < r and 0 <= yi < r):
                    continue
                rad = int(max(1, gaussian_radius((3, 3))))
                m = np.zeros((r, r), dtype=np.float32)
                draw_umich_gaussian(m, (xi, yi), rad)
                sel = m > 0
                gmap[0][sel] = (px - cx) / stride
                gmap[1][sel] = (py - cy) / stride
                mmap[sel] = 1.0
            gt[b] = torch.from_numpy(gmap).to(device)
            mask[b] = torch.from_numpy(mmap).to(device)
        pred = flows[-1]
        m = mask.expand_as(pred)
        denom = m.sum().clamp(min=1)
        fn = F.l1_loss if self.loss_norm == "l1" else F.smooth_l1_loss
        return (fn(pred, gt, reduction="none") * m).sum() / denom

    @torch.no_grad()
    def epe(self, flows, targets, stride, H, device):
        """Mean end-point error over supervised (valid) pixels of the most-recent pair."""
        pred = flows[-1]
        total, n = 0.0, 0
        for b, tg in enumerate(targets):
            fp = tg.get("flow_pairs")
            if fp is None or len(fp) == 0:
                continue
            for cx, cy, px, py in fp.numpy():
                xi, yi = int(cx / stride), int(cy / stride)
                if not (0 <= xi < H and 0 <= yi < H):
                    continue
                gx, gy = (px - cx) / stride, (py - cy) / stride
                pv = pred[b, :, yi, xi]
                total += float(((pv[0] - gx) ** 2 + (pv[1] - gy) ** 2) ** 0.5)
                n += 1
        return total / max(n, 1)
