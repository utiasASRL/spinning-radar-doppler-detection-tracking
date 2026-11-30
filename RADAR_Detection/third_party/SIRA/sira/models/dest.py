"""DEst pseudo-direction decoder head (SIRA Fig 4, Eq 10, 16-17).

G_DEst(Z_t, Z_tau)[p] -> 2D direction d_hat_{t|tau} = movement of the object at p from
frame tau to frame t, in feature-map pixels. Deformable conv captures large displacement.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import DeformConv2d


class DEst(nn.Module):
    def __init__(self, C=64):
        super().__init__()
        self.offset = nn.Conv2d(2 * C, 18, 3, padding=1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.dconv = DeformConv2d(2 * C, C, 3, padding=1)
        self.norm = nn.GroupNorm(8, C)
        self.out = nn.Conv2d(C, 2, 1)

    def forward(self, Zt, Ztau):
        """[N,C,h,w] x2 -> direction map [N,2,h,w]."""
        x = torch.cat([Zt, Ztau], dim=1)
        y = F.relu(self.norm(self.dconv(x, self.offset(x))))
        return self.out(y)


def sample_map(m, pts):
    """Bilinear-sample map [N,C,h,w] at feature coords pts [N,P,2] (x,y) -> [N,P,C]."""
    N, C, h, w = m.shape
    gx = pts[..., 0] / (w - 1) * 2 - 1
    gy = pts[..., 1] / (h - 1) * 2 - 1
    grid = torch.stack([gx, gy], -1).unsqueeze(1).to(m.dtype)   # [N,1,P,2]
    out = F.grid_sample(m, grid, align_corners=True)            # [N,C,1,P]
    return out[:, :, 0].transpose(1, 2)


def dest_loss(dest, Z, targets, stride):
    """Pseudo-direction loss over all ordered frame pairs (Eq 16-17).

    Z: [B,T,C,h,w] temporally enhanced features. targets: per-sample dicts with
    boxes_t (list T of (n,5) crop coords) and ids_t (list T of (n,) track ids).
    d_gt_{t|tau} = (p_t - p_tau)/stride, matched by track id; pairs with no common
    object contribute nothing.
    """
    B, T = Z.shape[:2]
    device = Z.device
    pairs = [(t, tau) for t in range(T) for tau in range(T) if tau != t]
    pts, gts, rows = [], [], []
    for pi, (t, tau) in enumerate(pairs):
        for b, tg in enumerate(targets):
            bt, it = tg["boxes_t"][t], tg["ids_t"][t]
            btau, itau = tg["boxes_t"][tau], tg["ids_t"][tau]
            if len(it) == 0 or len(itau) == 0:
                continue
            pos = {int(i): btau[j, :2] for j, i in enumerate(itau)}
            for j, i in enumerate(it):
                p_tau = pos.get(int(i))
                if p_tau is None:
                    continue
                pts.append(bt[j, :2] / stride)
                gts.append((bt[j, :2] - p_tau) / stride)
                rows.append(pi * B + b)
    if not pts:
        return Z.new_zeros(()), 0
    # one batched DEst forward over all ordered pairs: row layout = pair-major (pi*B + b)
    Zt = torch.cat([Z[:, t] for t, _ in pairs], 0)
    Ztau = torch.cat([Z[:, tau] for _, tau in pairs], 0)
    dmap = dest(Zt, Ztau)                                       # [P*B,2,h,w]
    pts_t = torch.stack(pts).to(device)
    gts_t = torch.stack(gts).to(device)
    rows_t = torch.tensor(rows, device=device)
    pred = sample_map(dmap[rows_t], pts_t.unsqueeze(1))[:, 0]   # [N,2]
    n = torch.norm(pred - gts_t, dim=1)
    total = torch.where(n < 1.0, 0.5 * n * n, n - 0.5).sum() / len(pts)
    return total, len(pts)
