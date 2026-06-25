"""Model registry — build a Detector from config by name.

Adding a model = implement the Detector interface in a new file and add one entry
here. Nothing else in the codebase needs to change.
"""
from .resnet_centernet import ResNetCenterNet

MODELS = {"resnet_centernet": ResNetCenterNet}


def build_detector(cfg_model, grid):
    cls = MODELS[cfg_model.name]
    return cls(depth=getattr(cfg_model, "depth", 50),
               pretrained=getattr(cfg_model, "pretrained", True), grid=grid)
