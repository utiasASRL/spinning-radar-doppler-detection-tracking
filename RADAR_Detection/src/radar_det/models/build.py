"""Model registry — build a Detector from config by name.

Adding a model = implement the Detector interface in a new file and add one entry
here. Nothing else in the codebase needs to change.
"""
import torch

from .resnet_centernet import ResNetCenterNet
from .rafd_det import RaFDDetector

MODELS = {"resnet_centernet": ResNetCenterNet, "rafd": RaFDDetector}

# config keys forwarded verbatim to RaFDDetector (everything else is its default)
_RAFD_KEYS = ("zero_init_extra", "n_frames", "tau", "stride", "n_layers", "n_heads", "topk", "flow_cost_res",
              "flow_cross_layers", "flow_mode", "flow_temp", "flow_loss_norm", "use_enhance",
              "use_flow", "flow_guided", "pretrained", "score_thr", "loss_weights")


def build_detector(cfg_model, grid, in_channels=1, seed=42):
    torch.manual_seed(seed)          # reproducible weight init (seed from config)
    torch.cuda.manual_seed_all(seed)
    cls = MODELS[cfg_model.name]
    if cls is RaFDDetector:
        kwargs = {k: getattr(cfg_model, k) for k in _RAFD_KEYS if hasattr(cfg_model, k)}
        lw = kwargs.get("loss_weights")
        if lw is not None and not isinstance(lw, dict):
            kwargs["loss_weights"] = vars(lw)      # SimpleNamespace -> dict
        return cls(grid=grid, in_channels=in_channels, **kwargs)
    # With a doppler-fusion module the encoder stays 1-ch (power); the doppler channels
    # (in_channels - 1) are routed to the fusion module instead of stem-stacked.
    fusion = getattr(cfg_model, "doppler_fusion", None)
    enc_in, dopp_ch = (1, in_channels - 1) if fusion else (in_channels, 0)
    return cls(depth=getattr(cfg_model, "depth", 50),
               pretrained=getattr(cfg_model, "pretrained", True), grid=grid,
               in_channels=enc_in, doppler_fusion=fusion, doppler_ch=dopp_ch)
