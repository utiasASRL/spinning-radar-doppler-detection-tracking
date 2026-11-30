"""Rotated-box mAP evaluator (single 'vehicle' class), VOC-style all-point AP.

Metrics: mAP at IoU thresholds {0.3, 0.5, 0.7} using oriented-box IoU (shapely).
Boxes are (cx, cy, w, h, theta) with the SDK corner convention (see data/geometry.py).
"""
import numpy as np
from shapely.geometry import Polygon

from ..data.geometry import box_to_corners

DEFAULT_THRESHOLDS = (0.3, 0.5, 0.7)


def _poly(box):
    p = Polygon(box_to_corners(box))
    if not p.is_valid:
        p = p.buffer(0)
    return p


def iou_matrix(pred_boxes, gt_boxes):
    """(M,5),(N,5) -> (M,N) rotated IoU. Center-distance gated: shapely runs only on
    pred/gt pairs whose centers are close enough to possibly overlap (huge speedup)."""
    pred_boxes = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 5)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 5)
    M, N = len(pred_boxes), len(gt_boxes)
    out = np.zeros((M, N), dtype=np.float64)
    if M == 0 or N == 0:
        return out
    # gate by center distance vs sum of half-diagonals
    pc = pred_boxes[:, :2]
    gc = gt_boxes[:, :2]
    pr = 0.5 * np.sqrt(pred_boxes[:, 2] ** 2 + pred_boxes[:, 3] ** 2)
    grr = 0.5 * np.sqrt(gt_boxes[:, 2] ** 2 + gt_boxes[:, 3] ** 2)
    d = np.sqrt(((pc[:, None, :] - gc[None, :, :]) ** 2).sum(-1))     # (M,N)
    gate = pr[:, None] + grr[None, :]
    pairs = np.argwhere(d < gate)
    if len(pairs) == 0:
        return out
    pred_polys = {}
    gt_polys = {}
    gt_area = {}
    for i, j in pairs:
        pp = pred_polys.get(i)
        if pp is None:
            pp = _poly(pred_boxes[i]); pred_polys[i] = pp
        gp = gt_polys.get(j)
        if gp is None:
            gp = _poly(gt_boxes[j]); gt_polys[j] = gp; gt_area[j] = gp.area
        if not pp.intersects(gp):
            continue
        inter = pp.intersection(gp).area
        union = pp.area + gt_area[j] - inter
        if union > 0:
            out[i, j] = inter / union
    return out


def rotated_nms(boxes, scores, iou_thr=0.1):
    """Greedy rotated-IoU NMS. boxes (M,5), scores (M,) -> kept indices (list)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 5)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    order = list(np.argsort(-scores))
    keep = []
    while order:
        i = order.pop(0)
        keep.append(i)
        if not order:
            break
        rest = np.array(order)
        ious = iou_matrix(boxes[i:i + 1], boxes[rest])[0]
        order = [int(r) for r, v in zip(rest, ious) if v < iou_thr]
    return keep


def _voc_ap(recall, precision):
    """All-point (area under PR curve) AP with precision envelope."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def eval_map(predictions, ground_truths, thresholds=DEFAULT_THRESHOLDS):
    """
    predictions:   list over images of dict {'boxes': (M,5), 'scores': (M,)}
    ground_truths: list over images of (N,5) arrays
    returns: dict {thr: AP}
    """
    n_gt_total = int(sum(len(g) for g in ground_truths))
    # pre-compute IoU per image once (reused across thresholds)
    per_img = []
    all_scores, all_img = [], []
    for img_id, pred in enumerate(predictions):
        boxes = np.asarray(pred["boxes"], dtype=np.float64).reshape(-1, 5)
        scores = np.asarray(pred["scores"], dtype=np.float64).reshape(-1)
        gt = np.asarray(ground_truths[img_id], dtype=np.float64).reshape(-1, 5)
        ious = iou_matrix(boxes, gt)
        per_img.append((scores, ious, len(gt)))
        for m in range(len(scores)):
            all_scores.append(scores[m])
            all_img.append((img_id, m))

    order = np.argsort(-np.asarray(all_scores)) if all_scores else np.array([], dtype=int)

    results = {}
    for thr in thresholds:
        gt_matched = [np.zeros(n, dtype=bool) for (_, _, n) in per_img]
        tp = np.zeros(len(order))
        fp = np.zeros(len(order))
        for rank, det_idx in enumerate(order):
            img_id, m = all_img[det_idx]
            scores, ious, n = per_img[img_id]
            if n == 0:
                fp[rank] = 1
                continue
            j = int(np.argmax(ious[m]))
            if ious[m, j] >= thr and not gt_matched[img_id][j]:
                tp[rank] = 1
                gt_matched[img_id][j] = True
            else:
                fp[rank] = 1
        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recall = tp_cum / max(n_gt_total, 1)
        precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
        results[thr] = _voc_ap(recall, precision) if len(order) else 0.0
    return results


def epe(pred_flow, gt_flow, mask=None):
    """End-point error: mean L2 over (masked) pixels. flows: (2,H,W)."""
    d = np.sqrt(((pred_flow - gt_flow) ** 2).sum(axis=0))
    if mask is not None:
        m = mask > 0
        return float(d[m].mean()) if m.any() else 0.0
    return float(d.mean())
