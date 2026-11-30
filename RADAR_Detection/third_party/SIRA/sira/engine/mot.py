"""MOT evaluation on the RADIATE test split: batched inference caches per-frame
detections (+DEst directions), a tracker pass produces id'd boxes, py-motmetrics
computes CLEAR/IDF1. Match distance = 1 - rotated IoU, threshold 0.5."""
import numpy as np
import torch
from torch.utils.data import DataLoader

import motmetrics as mm

from ..data import RadiateSeq, collate, load_boxes_ids
from ..track.tracker import SiraTracker, Track
from rafd.eval.rotated_map import iou_matrix

MOT_METRICS = ["mota", "motp", "idf1", "num_switches", "num_false_positives",
               "num_misses", "num_fragmentations", "mostly_tracked", "mostly_lost",
               "partially_tracked"]


@torch.no_grad()
def cache_detections(model, ds, device, batch_size=16, num_workers=8, score_thr=0.0,
                     topk=None):
    """-> dict (folder, frame) -> {boxes, scores, dirs}."""
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, collate_fn=collate, pin_memory=True)
    cache = {}
    for imgs, targets in loader:
        imgs = imgs.to(device, non_blocking=True)
        dets = model.detect_track(imgs, score_thr=score_thr, K=topk)
        for d, tg in zip(dets, targets):
            cache[(tg["folder"], tg["frame"])] = d
    return cache


def track_and_score(ds, cache, folders, tracker_kw=None, iou_thr=0.5, det_nms=None,
                    gt_margin=0.0):
    """Tracker pass + CLEAR/IDF1 on cached detections. det_nms: rotated-NMS IoU applied
    to detections before tracking (None = off)."""
    from rafd.eval.rotated_map import rotated_nms
    accs, names = [], []
    for folder in folders:
        tracker = SiraTracker(**(tracker_kw or {}))
        Track._next = 1
        acc = mm.MOTAccumulator(auto_id=True)
        ann = ds._ann[folder]
        n = min(len(ds._files[folder]), len(ann[0]["bboxes"]) if ann else 0)
        for k in range(n):
            det = cache.get((folder, k))
            if det is None:
                continue
            boxes, scores, dirs = det["boxes"], det["scores"], det.get("dirs")
            if det_nms is not None and len(scores) > 1:
                keep = rotated_nms(boxes, scores, iou_thr=det_nms)
                boxes, scores = boxes[keep], scores[keep]
                dirs = dirs[keep] if dirs is not None else None
            out = tracker.step(k, boxes, scores, dirs)
            gt_boxes, gt_ids = load_boxes_ids(ann, k, margin=gt_margin)
            pred_ids = [o[0] for o in out]
            pred_boxes = np.stack([o[1] for o in out]) if out else np.zeros((0, 5))
            if len(gt_boxes) and len(pred_boxes):
                iou = iou_matrix(gt_boxes, pred_boxes)
                dist = np.where(iou >= iou_thr, 1.0 - iou, np.nan)
            else:
                dist = np.zeros((len(gt_boxes), len(pred_boxes)))
            acc.update(gt_ids.tolist(), pred_ids, dist)
        accs.append(acc)
        names.append(folder)
    mh = mm.metrics.create()
    return mh.compute_many(accs, names=names, metrics=MOT_METRICS,
                           generate_overall=True)


def run_mot(model, cfg, device, tracker_kw=None, iou_thr=0.5, max_folders=None,
            det_nms=None):
    ds = RadiateSeq(cfg["root"], "test", n_frames=cfg["n_frames"],
                    tau=cfg.get("mot_tau", 1), drop_empty=False)
    folders = ds.folders if max_folders is None else ds.folders[:max_folders]
    cache = cache_detections(model, ds, device,
                             batch_size=cfg.get("batch_size", 16),
                             num_workers=cfg.get("num_workers", 8))
    return track_and_score(ds, cache, folders, tracker_kw, iou_thr, det_nms)
