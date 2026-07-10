"""Model registry — build a Detector from config by name.

Adding a model = implement the Detector interface in a new file and add one entry
here. Nothing else in the codebase needs to change.
"""
import torch

from .resnet_centernet import ResNetCenterNet

MODELS = {"resnet_centernet": ResNetCenterNet}


def build_detector(cfg_model, grid, in_channels=1, seed=42):
    torch.manual_seed(seed)          # reproducible weight init (seed from config)
    torch.cuda.manual_seed_all(seed)
    cls = MODELS[cfg_model.name]
    # With a doppler-fusion module the encoder stays 1-ch (power); the doppler channels
    # (in_channels - 1) are routed to the fusion module instead of stem-stacked.
    fusion = getattr(cfg_model, "doppler_fusion", None)
    enc_in, dopp_ch = (1, in_channels - 1) if fusion else (in_channels, 0)
    return cls(depth=getattr(cfg_model, "depth", 50),
               pretrained=getattr(cfg_model, "pretrained", True), grid=grid,
               in_channels=enc_in, doppler_fusion=fusion, doppler_ch=dopp_ch)
