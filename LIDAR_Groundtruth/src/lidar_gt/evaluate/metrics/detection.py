"""Detection metrics: BEV-IoU mAP, centre-distance mAP, range-binned AP,
TP/FP/FN counts.

Greedy score-sorted matching (KITTI/COCO/Waymo convention), one prediction at a
time. Hungarian assignment is not used here — for AP computation greedy is the
standard and is what makes results comparable to published numbers.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from .iou import bev_iou, box_range, center_distance_2d


# 101-point recall interpolation (COCO / Waymo convention).
_RECALL_POINTS = np.linspace(0.0, 1.0, 101)


def _greedy_match_one_frame(
    pred_boxes: np.ndarray,
    gt_boxes: np.ndarray,
    *,
    method: str,
    threshold: float,
    pred_order: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """One frame: returns (tp_flag, fp_flag) aligned with pred_order.

    A GT can only match once. Match criterion ('iou' >= threshold) or
    ('dist' <= threshold) on the best (greedy by pred score) match.
    """
    n_p = pred_boxes.shape[0]
    n_g = gt_boxes.shape[0]
    tp = np.zeros(n_p, dtype=bool)
    fp = np.zeros(n_p, dtype=bool)

    if n_p == 0:
        return tp, fp
    if n_g == 0:
        fp[:] = True
        return tp, fp

    if method == "iou":
        aff = bev_iou(pred_boxes, gt_boxes)
        good = aff >= threshold
        # For tie-breaking pick the highest IoU among valid candidates.
        score_mat = aff
        higher_is_better = True
    elif method == "dist":
        d = center_distance_2d(pred_boxes, gt_boxes)
        good = d <= threshold
        score_mat = -d
        higher_is_better = True
    else:
        raise ValueError(method)

    gt_taken = np.zeros(n_g, dtype=bool)
    for p_idx in pred_order:
        if n_g == 0:
            fp[p_idx] = True
            continue
        cand_mask = good[p_idx] & (~gt_taken)
        if not cand_mask.any():
            fp[p_idx] = True
            continue
        scores = np.where(cand_mask, score_mat[p_idx], -np.inf)
        g_idx = int(scores.argmax())
        tp[p_idx] = True
        gt_taken[g_idx] = True
    return tp, fp


def _compute_ap_from_pr(precision: np.ndarray, recall: np.ndarray) -> float:
    """101-point interpolated AP, COCO/Waymo style. precision/recall sorted by
    decreasing prediction score (i.e. recall is non-decreasing)."""
    if precision.size == 0:
        return 0.0
    # Make precision monotonically non-increasing from the right.
    p_interp = np.maximum.accumulate(precision[::-1])[::-1]
    aps = []
    for r in _RECALL_POINTS:
        valid = recall >= r
        aps.append(float(p_interp[valid].max()) if valid.any() else 0.0)
    return float(np.mean(aps))


def _select_class(entry: dict, class_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subset a per-frame entry to one class. Returns (boxes, scores, track_ids)."""
    n = entry["boxes"].shape[0]
    if n == 0:
        return entry["boxes"], entry["scores"], entry["track_ids"]
    mask = np.array([c == class_name for c in entry["classes"]], dtype=bool)
    return entry["boxes"][mask], entry["scores"][mask], entry["track_ids"][mask]


def _build_ignore_mask(entry: dict, ignore_classes: Sequence[str]) -> np.ndarray:
    """Boolean mask of GT boxes to treat as "ignore region" (Misc by default).

    Predictions overlapping these boxes don't count as FPs but also don't earn
    TPs. We implement this by removing such preds from the FP count BEFORE
    aggregating.
    """
    n = entry["boxes"].shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)
    return np.array([c in ignore_classes for c in entry["classes"]], dtype=bool)


def evaluate_detection_class(
    preds: Dict[str, dict],
    gt: Dict[str, dict],
    *,
    class_name: str = "Car",
    iou_thresholds: Sequence[float] = (0.25, 0.5, 0.7),
    dist_thresholds: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
    range_bins: Sequence[Tuple[float, float]] = ((0.0, 30.0), (30.0, 50.0), (50.0, 75.0)),
    ignore_classes: Sequence[str] = ("Misc",),
    min_pred_score: float = 0.0,
    max_range: float = 75.0,
) -> dict:
    """Run AP-style detection metrics for one class over one set of (preds, gt).

    Frames are matched by their string frame_id; GTs from frames not in preds
    become misses (each GT box → FN).
    """
    # ---- Phase 1: per-frame greedy matching at each threshold ----
    # We need to produce score-sorted TP/FP arrays per threshold, plus FN totals.

    # Common sort across thresholds: stable score-desc within each frame.
    frame_ids = sorted(gt.keys())

    iou_thresholds = list(iou_thresholds)
    dist_thresholds = list(dist_thresholds)

    # Storage per threshold: (score, is_tp) pairs from all frames.
    iou_records: Dict[float, List[Tuple[float, bool]]] = {t: [] for t in iou_thresholds}
    dist_records: Dict[float, List[Tuple[float, bool]]] = {t: [] for t in dist_thresholds}
    # Range-binned: per (threshold, bin_idx) → records (using IoU=0.5 only by convention)
    range_records: Dict[Tuple[float, int], List[Tuple[float, bool]]] = {}
    for bi in range(len(range_bins)):
        for t in iou_thresholds:
            range_records[(t, bi)] = []

    # Per-threshold cumulative GT count (positives), for recall denominator.
    n_gt_total = 0
    n_gt_per_bin = [0] * len(range_bins)

    # Tally TPs/FPs/FNs at the canonical operating threshold IoU=0.5 with
    # min_pred_score==0 — these become the "raw counts" reported.
    raw_tp = raw_fp = raw_fn = 0

    for fid in frame_ids:
        gt_entry = gt[fid]
        pred_entry = preds.get(fid)

        gt_boxes, _, _ = _select_class(gt_entry, class_name)
        # Within max_range only (matches the labels' ±75m promise).
        gt_in_range = box_range(gt_boxes) <= max_range
        gt_boxes = gt_boxes[gt_in_range]
        gt_ranges = box_range(gt_boxes)
        n_gt_total += gt_boxes.shape[0]
        for bi, (lo, hi) in enumerate(range_bins):
            n_gt_per_bin[bi] += int(((gt_ranges >= lo) & (gt_ranges < hi)).sum())

        ignore_mask_full = _build_ignore_mask(gt_entry, ignore_classes)
        ignore_boxes = gt_entry["boxes"][ignore_mask_full]

        if pred_entry is None:
            # No predictions for this frame: every GT becomes an FN.
            raw_fn += int(gt_boxes.shape[0])
            continue

        p_boxes, p_scores, _ = _select_class(pred_entry, class_name)
        if min_pred_score > 0:
            keep = p_scores >= min_pred_score
            p_boxes = p_boxes[keep]
            p_scores = p_scores[keep]
        if p_boxes.shape[0] == 0:
            raw_fn += int(gt_boxes.shape[0])
            continue

        # Sort by score desc once; reuse the order across thresholds.
        order = np.argsort(-p_scores, kind="stable")

        # IoU thresholds (incl. canonical 0.5 for raw counts).
        for t in iou_thresholds:
            tp_flags, fp_flags = _greedy_match_one_frame(
                p_boxes, gt_boxes, method="iou", threshold=t, pred_order=order)
            # Predictions that overlap an ignore-region GT and weren't TPs:
            # suppress them so they don't count as FPs.
            if ignore_boxes.shape[0] > 0 and fp_flags.any():
                ignore_iou = bev_iou(p_boxes[fp_flags], ignore_boxes)
                in_ignore = (ignore_iou > 0.1).any(axis=1)
                fp_flags_idx = np.flatnonzero(fp_flags)
                fp_flags[fp_flags_idx[in_ignore]] = False
            for i in order:
                if tp_flags[i] or fp_flags[i]:
                    iou_records[t].append((float(p_scores[i]), bool(tp_flags[i])))
            if t == 0.5:
                raw_tp += int(tp_flags.sum())
                raw_fp += int(fp_flags.sum())
                # FN for canonical: GTs not claimed by a TP.
                # Re-derive claimed mask:
                claimed = np.zeros(gt_boxes.shape[0], dtype=bool)
                aff = bev_iou(p_boxes, gt_boxes)
                taken = np.zeros(gt_boxes.shape[0], dtype=bool)
                for pi in order:
                    if not tp_flags[pi]:
                        continue
                    cand = (aff[pi] >= t) & (~taken)
                    if cand.any():
                        gi = int(np.where(cand, aff[pi], -np.inf).argmax())
                        taken[gi] = True
                        claimed[gi] = True
                raw_fn += int((~claimed).sum())

            # Range-binned records.
            # Each pred gets bucketed by its matched GT's range, or (if FP) by its own centre range.
            # We recompute per-pred match index to do this.
            for bi, (lo, hi) in enumerate(range_bins):
                tp_in_bin = np.zeros_like(tp_flags)
                fp_in_bin = np.zeros_like(fp_flags)
                if not (tp_flags.any() or fp_flags.any()):
                    continue
                aff = bev_iou(p_boxes, gt_boxes) if gt_boxes.shape[0] > 0 else None
                gt_r = gt_ranges if gt_boxes.shape[0] > 0 else None
                pred_r = box_range(p_boxes)
                taken = np.zeros(gt_boxes.shape[0], dtype=bool)
                for pi in order:
                    if tp_flags[pi]:
                        cand = (aff[pi] >= t) & (~taken)
                        gi = int(np.where(cand, aff[pi], -np.inf).argmax())
                        taken[gi] = True
                        if lo <= gt_r[gi] < hi:
                            tp_in_bin[pi] = True
                    elif fp_flags[pi]:
                        if lo <= pred_r[pi] < hi:
                            fp_in_bin[pi] = True
                for i in order:
                    if tp_in_bin[i] or fp_in_bin[i]:
                        range_records[(t, bi)].append((float(p_scores[i]), bool(tp_in_bin[i])))

        # Centre-distance thresholds.
        for t in dist_thresholds:
            tp_flags, fp_flags = _greedy_match_one_frame(
                p_boxes, gt_boxes, method="dist", threshold=t, pred_order=order)
            if ignore_boxes.shape[0] > 0 and fp_flags.any():
                # For distance criterion: suppress FPs whose centre is within
                # threshold of any ignore-region centre.
                ignore_d = center_distance_2d(p_boxes[fp_flags], ignore_boxes)
                in_ignore = (ignore_d <= t).any(axis=1)
                fp_flags_idx = np.flatnonzero(fp_flags)
                fp_flags[fp_flags_idx[in_ignore]] = False
            for i in order:
                if tp_flags[i] or fp_flags[i]:
                    dist_records[t].append((float(p_scores[i]), bool(tp_flags[i])))

    # ---- Phase 2: turn (score, tp) lists into AP per threshold ----
    def _ap_from_records(records: List[Tuple[float, bool]], n_pos: int) -> dict:
        if not records or n_pos == 0:
            return {"ap": 0.0, "n_tp": 0, "n_fp": 0, "n_fn": int(n_pos)}
        recs = sorted(records, key=lambda r: -r[0])
        tps = np.array([1 if r[1] else 0 for r in recs], dtype=np.int64)
        fps = 1 - tps
        cum_tp = np.cumsum(tps)
        cum_fp = np.cumsum(fps)
        precision = cum_tp / np.maximum(cum_tp + cum_fp, 1)
        recall = cum_tp / max(n_pos, 1)
        ap = _compute_ap_from_pr(precision, recall)
        return {
            "ap": ap,
            "n_tp": int(cum_tp[-1]),
            "n_fp": int(cum_fp[-1]),
            "n_fn": int(n_pos - cum_tp[-1]),
        }

    out = {
        "class": class_name,
        "n_gt": n_gt_total,
        "n_gt_per_range": dict(zip([f"{lo}-{hi}m" for lo, hi in range_bins], n_gt_per_bin)),
        "iou": {f"{t:.2f}": _ap_from_records(iou_records[t], n_gt_total)
                for t in iou_thresholds},
        "dist": {f"{t:.2f}m": _ap_from_records(dist_records[t], n_gt_total)
                 for t in dist_thresholds},
        "range_ap_iou": {
            f"{t:.2f}": {
                f"{lo}-{hi}m": _ap_from_records(range_records[(t, bi)], n_gt_per_bin[bi])
                for bi, (lo, hi) in enumerate(range_bins)
            }
            for t in iou_thresholds
        },
        "raw_iou_0.5": {"tp": raw_tp, "fp": raw_fp, "fn": raw_fn,
                        "precision": raw_tp / max(raw_tp + raw_fp, 1),
                        "recall":    raw_tp / max(raw_tp + raw_fn, 1)},
    }
    out["mAP_iou"] = float(np.mean([out["iou"][f"{t:.2f}"]["ap"] for t in iou_thresholds]))
    out["mAP_dist"] = float(np.mean([out["dist"][f"{t:.2f}m"]["ap"] for t in dist_thresholds]))
    return out
