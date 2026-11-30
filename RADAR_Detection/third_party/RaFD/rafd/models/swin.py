"""Minimal shifted-window (Swin-style) self-attention block for BEV feature enhancement."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def window_partition(x, ws):
    B, H, W, C = x.shape
    x = x.view(B, H // ws, ws, W // ws, ws, C)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, ws * ws, C)


def window_unpartition(w, ws, H, W):
    B = w.shape[0] // ((H // ws) * (W // ws))
    x = w.view(B, H // ws, W // ws, ws, ws, -1)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(B, H, W, -1)


class WindowAttn(nn.Module):
    def __init__(self, dim, window, n_heads=1, shift=0):
        super().__init__()
        self.window, self.shift = window, shift
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, x):
        # x [B,C,H,W]
        B, C, H, W = x.shape
        ws = self.window
        h = x.permute(0, 2, 3, 1)                     # B,H,W,C
        shortcut = h
        h = self.norm1(h)
        if self.shift:
            h = torch.roll(h, (-self.shift, -self.shift), dims=(1, 2))
        win = window_partition(h, ws)                 # (nW*B, ws*ws, C)
        a, _ = self.attn(win, win, win)
        h = window_unpartition(a, ws, H, W)
        if self.shift:
            h = torch.roll(h, (self.shift, self.shift), dims=(1, 2))
        h = shortcut + h
        h = h + self.mlp(self.norm2(h))
        return h.permute(0, 3, 1, 2)                  # B,C,H,W


class FeatureEnhance(nn.Module):
    """One Swin block pair: regular window then shifted window (single-head)."""
    def __init__(self, dim, window=32, n_heads=1):
        super().__init__()
        self.w = WindowAttn(dim, window, n_heads, shift=0)
        self.sw = WindowAttn(dim, window, n_heads, shift=window // 2)

    def forward(self, x):
        return self.sw(self.w(x))
