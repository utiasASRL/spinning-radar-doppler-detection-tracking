"""Eval a RaFD checkpoint: mAP@0.05 (all-point) + EPE (flow end-point error, feature-px).
Usage: python tools/eval_rafd.py <ckpt> <n_frames>"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from torch.utils.data import DataLoader
from rafd.models.rafd import RaFD
from rafd.data.radiate import RadiateDetection, collate
from rafd.eval.rotated_map import eval_map

dev = "cuda"
ckpt, nf = sys.argv[1], int(sys.argv[2])
flow_mode = sys.argv[3] if len(sys.argv) > 3 else "costvol"
flow_gate = len(sys.argv) > 4 and sys.argv[4] == "gate"
m = RaFD(n_frames=nf, use_flow=True, flow_guided=True, use_enhance=True, ego_align=False,
         flow_cost_res=24, flow_cross_layers=1, flow_mode=flow_mode, flow_gate=flow_gate).to(dev)
m.load_state_dict(torch.load(ckpt, map_location=dev)); m.eval()
ds = RadiateDetection("/raid/dli/radiate", "test", n_frames=nf, tau=1, drop_empty=False, return_flow=True)
loader = DataLoader(ds, batch_size=24, shuffle=False, collate_fn=collate, num_workers=8)
preds, gts, epes = [], [], []
with torch.no_grad():
    for imgs, targets in loader:
        imgs = imgs.to(dev)
        preds.extend(m.detect(imgs, targets=None, score_thr=0.05))
        for t in targets:
            gts.append(t["boxes"].numpy())
        # EPE on frames that have flow pairs
        _, _, flow = m.extract(imgs, None)
        if flow is not None:
            H = flow[-1].shape[-1]
            e = m.flow.epe(flow, targets, m.stride, H, dev)
            epes.append(e)
r = eval_map(preds, gts)
print(f"{os.path.basename(os.path.dirname(ckpt))}  ({nf}-frame)  mAP@0.05 all-point:", flush=True)
print(f"   @0.3={r[0.3]*100:.2f}  @0.5={r[0.5]*100:.2f}  @0.7={r[0.7]*100:.2f}", flush=True)
print(f"   EPE (mean over flow-pair pixels, in FEATURE-px @ stride {m.stride}) = {np.mean(epes):.2f}", flush=True)
