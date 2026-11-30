"""Extended Temporal Relation (ETR): cyclic frame stacking, top-K selection, masked MCA,
temporal window attention (TWA) and temporally regrouped window attention (TRWA).

Shapes: B batch, T frames (dim 1, ordered OLDEST -> NEWEST), U window size (T % U == 0),
K selected features/frame, C feature channels, D positional-encoding dim.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF = -1e10


def cyclic_stacks(imgs, U):
    """[B,T,1,H,W] -> [B,T,U,H,W] backbone inputs (SIRA Eq 5).

    Frames are grouped into T/U windows of U consecutive frames; every frame's stack
    holds its window's frames in descending time order starting from itself, wrapping
    cyclically. U=2 reduces to TempoRadar's (I_{c+p}, I_{p+c}) pair.
    """
    B, T, _, H, W = imgs.shape
    assert T % U == 0, (T, U)
    x = imgs[:, :, 0]
    stacks = []
    for f in range(T):
        w = f // U
        newest_first = list(range(w * U + U - 1, w * U - 1, -1))
        p = newest_first.index(f)
        order = newest_first[p:] + newest_first[:p]
        stacks.append(x[:, order])
    return torch.stack(stacks, dim=1)


class TopK(nn.Module):
    """Pre-heatmap feature selector S_K (TempoRadar Eq 3): top-K coords per frame."""

    def __init__(self, C, K):
        super().__init__()
        self.K = K
        self.pre_hm = nn.Sequential(
            nn.Conv2d(C, C, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(C, 1, 1))
        self.pre_hm[-1].bias.data.fill_(-2.19)

    def forward(self, Z):
        """Z [B,T,C,h,w] -> feats [B,T,K,C], coords [B,T,K,2] (x,y), inds [B,T,K],
        prehm logits [B,T,1,h,w]."""
        B, T, C, h, w = Z.shape
        logits = self.pre_hm(Z.flatten(0, 1))                    # [BT,1,h,w]
        flat = logits.flatten(1)                                 # [BT,hw]
        _, inds = flat.topk(self.K, dim=1)                       # [BT,K]
        xs = (inds % w).float()
        ys = (inds // w).float()
        coords = torch.stack([xs, ys], -1).view(B, T, self.K, 2)
        zf = Z.flatten(0, 1).flatten(2)                          # [BT,C,hw]
        feats = zf.gather(2, inds.unsqueeze(1).expand(-1, C, -1))  # [BT,C,K]
        feats = feats.transpose(1, 2).reshape(B, T, self.K, C)
        return feats, coords, inds.view(B, T, self.K), logits.view(B, T, 1, h, w)


def refill(Z, feats, inds):
    """Scatter enhanced features back into Z at their spatial coords."""
    B, T, C, h, w = Z.shape
    zf = Z.flatten(0, 1).flatten(2).clone()                      # [BT,C,hw]
    K = inds.shape[-1]
    idx = inds.view(B * T, 1, K).expand(-1, C, -1)
    src = feats.reshape(B * T, K, C).transpose(1, 2).to(zf.dtype)   # LN is fp32 under AMP
    zf.scatter_(2, idx, src)
    return zf.view(B, T, C, h, w)


def frame_mask(frame_ids, device):
    """Additive mask per Eq 19 (generalized to U frames): allowed (self or cross-frame)
    entries get +1, intra-frame off-diagonal entries get -1e10."""
    fi = frame_ids.to(device)
    same = fi[:, None] == fi[None, :]
    eye = torch.eye(len(fi), dtype=torch.bool, device=device)
    allowed = ~same | eye
    return torch.where(allowed, 1.0, NEG_INF)


class MaskedMCA(nn.Module):
    """Masked multi-head cross-attention (Eq 4) + FFN, post-LN transformer block.
    Keys/queries see [feature ; positional encoding]; values are features only."""

    def __init__(self, C, D, n_heads=4, ffn_mult=2):
        super().__init__()
        assert C % n_heads == 0
        self.h = n_heads
        self.dh = C // n_heads
        self.q = nn.Linear(C + D, C)
        self.k = nn.Linear(C + D, C)
        self.v = nn.Linear(C, C)
        self.proj = nn.Linear(C, C)
        self.norm1 = nn.LayerNorm(C)
        self.norm2 = nn.LayerNorm(C)
        self.ffn = nn.Sequential(nn.Linear(C, ffn_mult * C), nn.ReLU(inplace=True),
                                 nn.Linear(ffn_mult * C, C))

    def forward(self, feats, pos, mask):
        """feats [*,n,C], pos [*,n,D], mask [n,n] additive."""
        x = torch.cat([feats, pos], -1)
        shp = feats.shape[:-2]
        n = feats.shape[-2]

        def heads(t):
            return t.view(*shp, n, self.h, self.dh).transpose(-3, -2)   # [*,h,n,dh]

        q, k, v = heads(self.q(x)), heads(self.k(x)), heads(self.v(feats))
        att = q @ k.transpose(-2, -1) / math.sqrt(self.dh) + mask
        out = (att.softmax(-1) @ v).transpose(-3, -2).reshape(*shp, n, -1)
        h = self.norm1(feats + self.proj(out))
        return self.norm2(h + self.ffn(h))


class TWA(nn.Module):
    """Temporal window attention: masked MCA x H1 within each U-frame window."""

    def __init__(self, C, D, U, K, H1=2, n_heads=4):
        super().__init__()
        self.U, self.K = U, K
        self.blocks = nn.ModuleList([MaskedMCA(C, D, n_heads) for _ in range(H1)])
        self.register_buffer("fid", torch.arange(U).repeat_interleave(K), persistent=False)

    def forward(self, H, P):
        B, T, K, C = H.shape
        W = T // self.U
        h = H.reshape(B, W, self.U * K, C)
        p = P.reshape(B, W, self.U * K, -1)
        mask = frame_mask(self.fid, H.device)
        for blk in self.blocks:
            h = blk(h, p, mask)
        return h.view(B, T, K, C)


class TRWA(nn.Module):
    """Temporally regrouped window attention (Eq 7): patch each frame's K features
    (size M, stride S), regroup patch w across windows into U*Omega new windows of
    (T/U)*M tokens, masked MCA x H2, reverse-regroup with overlap merging."""

    def __init__(self, C, D, U, K, M=None, S=None, H2=2, n_heads=4, merge="max"):
        super().__init__()
        self.U, self.K = U, K
        self.M = M if M is not None else K // 2
        self.S = S if S is not None else K // 4
        assert (K - self.M) % self.S == 0
        self.starts = list(range(0, K - self.M + 1, self.S))
        self.merge = merge
        self.blocks = nn.ModuleList([MaskedMCA(C, D, n_heads) for _ in range(H2)])

    def forward(self, H, P):
        B, T, K, C = H.shape
        W = T // self.U
        groups, gpos = [], []
        for j in range(self.U):
            hj = H[:, j::self.U]                                # [B,W,K,C] frames j of each window
            pj = P[:, j::self.U]
            for s0 in self.starts:
                groups.append(hj[:, :, s0:s0 + self.M].reshape(B, W * self.M, C))
                gpos.append(pj[:, :, s0:s0 + self.M].reshape(B, W * self.M, -1))
        G = torch.stack(groups, 1)                              # [B, U*Om, W*M, C]
        GP = torch.stack(gpos, 1)
        fid = torch.arange(W).repeat_interleave(self.M)         # one frame per patch
        mask = frame_mask(fid, H.device)
        for blk in self.blocks:
            G = blk(G, GP, mask)
        # reverse regrouping with overlap merge: one buffer slot per patch, then reduce
        # over the patch dim (avoids in-place read-modify-write on overlapping slices).
        Om = len(self.starts)
        Gv = G.view(B, self.U, Om, W, self.M, C)
        fill = NEG_INF if self.merge == "max" else 0.0
        buf = G.new_full((B, self.U, Om, W, K, C), fill)
        for oi, s0 in enumerate(self.starts):
            buf[:, :, oi, :, s0:s0 + self.M] = Gv[:, :, oi]
        if self.merge == "max":
            out = buf.max(dim=2).values                         # [B,U,W,K,C]
        else:
            out = buf.sum(dim=2)
            if self.merge == "mean":
                cnt = torch.zeros(K, device=H.device)
                for s0 in self.starts:
                    cnt[s0:s0 + self.M] += 1
                out = out / cnt.view(1, 1, 1, K, 1)
        # (w, j) -> frame index w*U + j
        return out.permute(0, 2, 1, 3, 4).reshape(B, T, K, C)


class ETR(nn.Module):
    """L x (TWA -> TRWA) over top-K features, then refill. TRWA is skipped when U == T
    (single window: ETR reduces to TempoRadar's TRL)."""

    def __init__(self, C, K, T, U, D=64, H1=2, H2=2, L=1, M=None, S=None,
                 n_heads=4, merge="max"):
        super().__init__()
        self.topk = TopK(C, K)
        self.posenc = nn.Linear(2, D)
        self.stages = nn.ModuleList()
        for _ in range(L):
            twa = TWA(C, D, U, K, H1, n_heads)
            trwa = TRWA(C, D, U, K, M, S, H2, n_heads, merge) if U < T else None
            self.stages.append(nn.ModuleList([twa] if trwa is None else [twa, trwa]))

    def forward(self, Z):
        """Z [B,T,C,h,w] -> (refilled Z, prehm logits [B,T,1,h,w])."""
        h, w = Z.shape[-2:]
        feats, coords, inds, prehm = self.topk(Z)
        norm = coords / torch.tensor([w, h], device=Z.device, dtype=coords.dtype)
        P = self.posenc(norm)
        H = feats
        for stage in self.stages:
            for mod in stage:
                H = mod(H, P)
        return refill(Z, H, inds), prehm
