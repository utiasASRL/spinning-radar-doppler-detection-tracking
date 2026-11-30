#!/usr/bin/env python
"""RaFD training entrypoint. Usage: python train.py configs/xxx.yaml [--key val ...]"""
import argparse
import sys
import yaml
import torch

from rafd.engine.trainer import train


def build_model(cfg):
    if cfg["model"] == "center":
        from rafd.models.detector import CenterDetector
        return CenterDetector(in_channels=1, pretrained=cfg.get("pretrained_backbone", False),
                              K=cfg.get("eval_topk", 100))
    if cfg["model"] == "centerformer":
        from rafd.models.centerformer import CenterFormer
        return CenterFormer(in_channels=1, pretrained=cfg.get("pretrained_backbone", False),
                            n_layers=cfg.get("n_layers", 3), K=cfg.get("eval_topk", 100),
                            stride=cfg.get("stride", 4))
    if cfg["model"] == "rafd":
        from rafd.models.rafd import RaFD
        return RaFD(in_channels=1, pretrained=cfg.get("pretrained_backbone", False),
                    n_layers=cfg.get("n_layers", 3), n_heads=cfg.get("n_heads", 8),
                    K=cfg.get("eval_topk", 100),
                    n_frames=cfg["n_frames"], tau=cfg["tau"],
                    use_enhance=cfg.get("use_enhance", False),
                    use_flow=cfg.get("use_flow", False),
                    flow_guided=cfg.get("flow_guided", False),
                    ego_align=cfg.get("ego_align", True),
                    flow_cost_res=cfg.get("flow_cost_res", 32),
                    flow_cross_layers=cfg.get("flow_cross_layers", 2),
                    flow_mode=cfg.get("flow_mode", "costvol"),
                    flow_gate=cfg.get("flow_gate", False),
                    flow_loss_norm=cfg.get("flow_loss_norm", "l1"),
                    flow_temp=cfg.get("flow_temp", True),
                    flow_detach=cfg.get("flow_detach", False))
    raise ValueError(cfg["model"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--override", nargs="*", default=[], help="key=value overrides")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    for kv in args.override:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    print("CONFIG:", cfg)
    torch.manual_seed(cfg.get("seed", 0))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg)
    n = sum(p.numel() for p in model.parameters())
    print(f"model params: {n/1e6:.2f}M")
    best = train(model, cfg, device)
    print("BEST mAP@0.5:", best)


if __name__ == "__main__":
    main()
