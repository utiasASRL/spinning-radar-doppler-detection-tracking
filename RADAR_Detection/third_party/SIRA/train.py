#!/usr/bin/env python
"""SIRA training entrypoint. Usage: python train.py configs/xxx.yaml [--key val ...]"""
import argparse
import yaml
import torch

import sira  # noqa: F401  (installs ../RaFD on sys.path)
from sira.models.sira import build_model
from sira.engine.trainer import train


def parse_overrides(pairs):
    out = {}
    for k, v in zip(pairs[::2], pairs[1::2]):
        k = k.lstrip("-")
        try:
            out[k] = yaml.safe_load(v)
        except yaml.YAMLError:
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    cfg.update(parse_overrides(args.overrides))
    torch.manual_seed(cfg.get("seed", 0))

    model = build_model(cfg)
    cfg.setdefault("n_frames", model.T)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: variant={cfg.get('variant')} depth={cfg.get('depth', 34)} "
          f"T={model.T} U={model.U} params={n_params/1e6:.1f}M")
    print(yaml.dump(cfg, default_flow_style=None))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best = train(model, cfg, device)
    print(f"BEST mAP@{cfg.get('select_metric', 0.5)}: {best:.4f}")


if __name__ == "__main__":
    main()
