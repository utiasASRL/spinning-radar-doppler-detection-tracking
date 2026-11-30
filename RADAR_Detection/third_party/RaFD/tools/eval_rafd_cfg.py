"""Config-driven RaFD eval: builds the model from the SAME yaml used to train it (via train.build_model),
so architecture always matches the checkpoint. Evals on the test split at score_thr 0.05 + EPE.
Usage: python tools/eval_rafd_cfg.py <config.yaml> <ckpt.pth>"""
import os, sys, yaml
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from torch.utils.data import DataLoader
from train import build_model
from rafd.data.radiate import RadiateDetection, collate
from rafd.eval.rotated_map import eval_map

dev = "cuda"
cfg = yaml.safe_load(open(sys.argv[1]))
ckpt = sys.argv[2]
nf = cfg["n_frames"]

m = build_model(cfg).to(dev)
m.load_state_dict(torch.load(ckpt, map_location=dev)); m.eval()
ds = RadiateDetection(cfg["root"], "test", n_frames=nf, tau=cfg.get("tau", 1),
                      drop_empty=False, return_flow=True)
loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate, num_workers=8)
preds, gts, epes = [], [], []
with torch.no_grad():
    for imgs, targets in loader:
        imgs = imgs.to(dev)
        preds.extend(m.detect(imgs, targets=None, score_thr=0.05))
        for t in targets:
            gts.append(t["boxes"].numpy())
        _, _, flow = m.extract(imgs, None)
        if flow is not None:
            H = flow[-1].shape[-1]
            epes.append(m.flow.epe(flow, targets, m.stride, H, dev))
r = eval_map(preds, gts)
tag = os.path.basename(os.path.dirname(ckpt))
print(f"{tag}  ({nf}-frame, {os.path.basename(sys.argv[1])})  score_thr 0.05:", flush=True)
print(f"   @0.3={r[0.3]*100:.2f}  @0.5={r[0.5]*100:.2f}  @0.7={r[0.7]*100:.2f}"
      f"   EPE={np.mean(epes):.2f}" if epes else
      f"   @0.3={r[0.3]*100:.2f}  @0.5={r[0.5]*100:.2f}  @0.7={r[0.7]*100:.2f}", flush=True)
