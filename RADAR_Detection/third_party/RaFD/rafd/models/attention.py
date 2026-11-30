"""Single-scale deformable attention in pure PyTorch (grid_sample; no custom CUDA op)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DeformAttn(nn.Module):
    """Query features attend to a BEV value map at learned sampling offsets around a
    per-query reference point. ref given in normalized [0,1] (x, y)."""
    def __init__(self, dim, n_heads=8, n_points=4):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads, self.n_points, self.dim = n_heads, n_points, dim
        self.sampling_offsets = nn.Linear(dim, n_heads * n_points * 2)
        self.attn_weights = nn.Linear(dim, n_heads * n_points)
        self.value_proj = nn.Conv2d(dim, dim, 1)
        self.out_proj = nn.Linear(dim, dim)
        self._reset()

    def _reset(self):
        nn.init.zeros_(self.sampling_offsets.weight)
        nn.init.zeros_(self.sampling_offsets.bias)
        nn.init.zeros_(self.attn_weights.weight)
        nn.init.zeros_(self.attn_weights.bias)

    def forward(self, q, ref, V):
        # q [B,K,C], ref [B,K,2] in [0,1], V [B,C,H,W]
        B, K, C = q.shape
        nh, npt, hd = self.n_heads, self.n_points, C // self.n_heads
        H, W = V.shape[-2:]
        value = self.value_proj(V).view(B, nh, hd, H, W).reshape(B * nh, hd, H, W)
        offsets = self.sampling_offsets(q).view(B, K, nh, npt, 2)
        aw = torch.softmax(self.attn_weights(q).view(B, K, nh, npt), dim=-1)
        norm = torch.tensor([W, H], device=q.device, dtype=q.dtype)
        loc = ref[:, :, None, None, :] + offsets / norm            # [B,K,nh,npt,2] in ~[0,1]
        grid = (2 * loc - 1).permute(0, 2, 1, 3, 4).reshape(B * nh, K, npt, 2)
        sampled = F.grid_sample(value, grid, mode="bilinear",
                                padding_mode="zeros", align_corners=False)  # [B*nh,hd,K,npt]
        sampled = sampled.view(B, nh, hd, K, npt)
        aw = aw.permute(0, 2, 1, 3).unsqueeze(2)                    # [B,nh,1,K,npt]
        out = (sampled * aw).sum(-1).permute(0, 3, 1, 2).reshape(B, K, C)
        return self.out_proj(out)


class TemporalDeformAttn(nn.Module):
    """Deformable attention over T frames' BEV value maps. Each frame gets its OWN learned
    sampling offsets (so it can align to the current query despite ego motion) plus any per-frame
    reference-point shift (ego/flow). Aggregates T*n_points sampled locations with softmax weights."""
    def __init__(self, dim, n_heads=8, n_points=4, n_frames=4):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads, self.n_points, self.dim, self.T = n_heads, n_points, dim, n_frames
        self.sampling_offsets = nn.Linear(dim, n_frames * n_heads * n_points * 2)
        self.attn_weights = nn.Linear(dim, n_frames * n_heads * n_points)
        self.value_proj = nn.Conv2d(dim, dim, 1)
        self.out_proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.sampling_offsets.weight); nn.init.zeros_(self.sampling_offsets.bias)
        nn.init.zeros_(self.attn_weights.weight); nn.init.zeros_(self.attn_weights.bias)

    def forward(self, q, refs, V):
        # q [B,K,C]; refs [B,K,T,2] in [0,1]; V [B,T,C,H,W]
        B, K, C = q.shape
        T = V.shape[1]
        nh, npt, hd = self.n_heads, self.n_points, C // self.n_heads
        H, W = V.shape[-2:]
        value = self.value_proj(V.flatten(0, 1)).view(B, T, nh, hd, H, W)
        norm = torch.tensor([W, H], device=q.device, dtype=q.dtype)
        offsets = self.sampling_offsets(q).view(B, K, T, nh, npt, 2)          # per-frame offsets
        loc = refs[:, :, :, None, None, :] + offsets / norm                  # [B,K,T,nh,npt,2]
        grids = 2 * loc - 1
        aw = torch.softmax(self.attn_weights(q).view(B, K, nh, T * npt), dim=-1)
        sampled = []
        for t in range(T):
            vt = value[:, t].reshape(B * nh, hd, H, W)
            gt = grids[:, :, t].permute(0, 2, 1, 3, 4).reshape(B * nh, K, npt, 2)
            st = F.grid_sample(vt, gt, mode="bilinear", padding_mode="zeros",
                               align_corners=False)                          # [B*nh,hd,K,npt]
            sampled.append(st.view(B, nh, hd, K, npt))
        sampled = torch.cat(sampled, dim=-1)                                 # [B,nh,hd,K,T*npt]
        aw = aw.permute(0, 2, 1, 3).unsqueeze(2)                             # [B,nh,1,K,T*npt]
        out = (sampled * aw).sum(-1).permute(0, 3, 1, 2).reshape(B, K, C)
        return self.out_proj(out)


def sample_features(V, ref):
    """Bilinear-sample V [B,C,H,W] at ref [B,K,2] in [0,1] -> [B,K,C]."""
    grid = (2 * ref - 1).unsqueeze(2)                              # [B,K,1,2]
    s = F.grid_sample(V, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return s.squeeze(-1).permute(0, 2, 1)                          # [B,K,C]


def pos_enc_2d(ref, dim):
    """Sinusoidal 2D positional encoding for ref [B,K,2] in [0,1] -> [B,K,dim]."""
    B, K, _ = ref.shape
    d = dim // 2
    device = ref.device
    freq = torch.arange(d // 2, device=device, dtype=torch.float32)
    freq = 1.0 / (10000 ** (2 * freq / d))
    out = []
    for i in range(2):
        v = ref[..., i:i + 1] * 100.0 * freq            # [B,K,d/2]
        out += [torch.sin(v), torch.cos(v)]
    pe = torch.cat(out, dim=-1)
    if pe.shape[-1] < dim:
        pe = F.pad(pe, (0, dim - pe.shape[-1]))
    return pe[..., :dim]
