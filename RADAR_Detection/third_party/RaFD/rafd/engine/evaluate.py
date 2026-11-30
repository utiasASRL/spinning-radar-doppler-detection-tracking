"""Evaluation loop -> mAP@{0.3,0.5,0.7}."""
import time
import torch

from ..eval.rotated_map import eval_map, rotated_nms, DEFAULT_THRESHOLDS


@torch.no_grad()
def evaluate(model, loader, device, stride=None, K=100, score_thr=0.1,
             thresholds=DEFAULT_THRESHOLDS, max_frames=None, verbose=False, nms_iou=None):
    model.eval()
    preds, gts = [], []
    n = 0
    t0 = time.time()
    for imgs, targets in loader:
        imgs = imgs.to(device, non_blocking=True)
        dets = model.detect(imgs, targets=targets, score_thr=score_thr, K=K)
        if nms_iou is not None:
            for d in dets:
                if len(d["scores"]):
                    k = rotated_nms(d["boxes"], d["scores"], iou_thr=nms_iou)
                    d["boxes"], d["scores"] = d["boxes"][k], d["scores"][k]
        for b, tg in enumerate(targets):
            preds.append(dets[b])
            gts.append(tg["boxes"].numpy())
        n += len(targets)
        if max_frames and n >= max_frames:
            break
    res = eval_map(preds, gts, thresholds)
    if verbose:
        print(f"[eval] {n} frames in {time.time()-t0:.1f}s  " +
              "  ".join(f"mAP@{t}={res[t]*100:.2f}" for t in thresholds))
    return res
