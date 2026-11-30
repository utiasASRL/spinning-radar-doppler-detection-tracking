#!/usr/bin/env python
"""Detection mAP eval: python tools/eval_det.py configs/x.yaml CKPT [--score-thr 0.05]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import yaml
from torch.utils.data import DataLoader

import sira  # noqa: F401
from sira.models.sira import build_model
from sira.data import RadiateSeq, collate
from rafd.engine.evaluate import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("ckpt")
    ap.add_argument("--score-thr", type=float, default=0.05)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--nms-iou", type=float, default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    model = build_model(cfg)
    cfg.setdefault("n_frames", model.T)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.to(device)

    ds = RadiateSeq(cfg["root"], "test", n_frames=cfg["n_frames"],
                    tau=cfg.get("tau", 1), drop_empty=False)
    loader = DataLoader(ds, batch_size=cfg.get("batch_size", 16), shuffle=False,
                        num_workers=cfg.get("num_workers", 8), collate_fn=collate,
                        pin_memory=True)
    res = evaluate(model, loader, device, stride=model.stride, K=args.topk,
                   score_thr=args.score_thr, max_frames=args.max_frames,
                   verbose=True, nms_iou=args.nms_iou)
    print("  ".join(f"mAP@{t}={res[t]*100:.2f}" for t in (0.3, 0.5, 0.7)))


if __name__ == "__main__":
    main()
