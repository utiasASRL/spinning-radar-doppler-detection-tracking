"""Doppler fusion modules — inject [velocity, validity] into the detector WITHOUT
touching the pretrained power encoder.

The detector always runs its pristine 1-channel ResNet on the power channel; a
DopplerFusion module (selected by `model.doppler_fusion`) adds the doppler signal via
one of two hooks:

    preprocess(power, dopp) -> power'   enhance the 1-ch image before the pretrained stem
    fuse(feat, dopp)        -> feat'    modulate the encoder's stride-4 feature before heads

Every module is IDENTITY AT INIT (returns power/feat unchanged), so a run starts exactly
at the power-only baseline and can only move if doppler earns it. `aux_loss()` lets a
module add a training loss (unused by A/B/C; for a future VAE). Add an idea = one
`@register`-ed subclass; nothing else changes.
"""
from __future__ import annotations
import torch
import torch.nn as nn

FUSIONS = {}


def register(name):
    def deco(cls):
        FUSIONS[name] = cls
        return cls
    return deco


def build_fusion(name, dopp_ch: int):
    """name -> module (or None for the legacy no-fusion path)."""
    return FUSIONS[name](dopp_ch) if name else None


class DopplerFusion(nn.Module):
    """Base = identity. Subclass overrides preprocess (pre-stem) or fuse (post-encoder)."""
    def __init__(self, dopp_ch: int):
        super().__init__()
        self.dopp_ch = dopp_ch

    def preprocess(self, power, dopp):
        return power

    def fuse(self, feat, dopp):
        return feat

    def aux_loss(self):
        return 0.0


@register("highlight")
class Highlight(DopplerFusion):
    """A) Preprocess: power' = power * (1 + alpha*tanh(cnn(dopp))). Full-res, so the output
    stays a 1-ch power-like image fed to the pretrained stem (model-agnostic / portable).
    Last conv zero-init -> tanh(0)=0 -> identity. Bounded multiplier in [1-alpha, 1+alpha]."""
    def __init__(self, dopp_ch, alpha: float = 1.0, hidden: int = 8):
        super().__init__(dopp_ch)
        self.alpha = alpha
        self.net = nn.Sequential(
            nn.Conv2d(dopp_ch, hidden, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def preprocess(self, power, dopp):
        return power * (1.0 + self.alpha * torch.tanh(self.net(dopp)))


@register("film")
class DopplerFiLM(DopplerFusion):
    """B) Post-encoder FiLM: feat' = feat*(1+gamma(dopp)) + beta(dopp), spatially varying at
    stride 4. dopp is downsampled to the feature stride; the (gamma,beta) conv is zero-init
    -> identity at start. Few params, conditions the power features on doppler."""
    def __init__(self, dopp_ch, feat_ch: int = 64, hidden: int = 32):
        super().__init__(dopp_ch)
        self.enc = nn.Sequential(
            nn.Conv2d(dopp_ch, hidden, 3, stride=2, padding=1), nn.ReLU(inplace=True),   # /2
            nn.Conv2d(hidden, hidden, 3, stride=2, padding=1), nn.ReLU(inplace=True),     # /4
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(hidden, 2 * feat_ch, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def fuse(self, feat, dopp):
        gamma, beta = self.head(self.enc(dopp)).chunk(2, dim=1)
        return feat * (1.0 + gamma) + beta


@register("branch")
class GatedBranch(DopplerFusion):
    """C) Post-encoder gated branch: feat' = feat + g * branch(dopp), g = Parameter(0). The
    doppler branch is its own from-scratch CNN to a stride-4 64-ch feature; g starts at 0 so
    the output is exactly baseline and can only add if it lowers loss (hard floor)."""
    def __init__(self, dopp_ch, feat_ch: int = 64, hidden: int = 32):
        super().__init__(dopp_ch)
        self.branch = nn.Sequential(
            nn.Conv2d(dopp_ch, hidden, 3, stride=2, padding=1), nn.ReLU(inplace=True),   # /2
            nn.Conv2d(hidden, hidden, 3, stride=2, padding=1), nn.ReLU(inplace=True),     # /4
            nn.Conv2d(hidden, feat_ch, 3, padding=1),
        )
        self.gate = nn.Parameter(torch.zeros(1))

    def fuse(self, feat, dopp):
        return feat + self.gate * self.branch(dopp)
