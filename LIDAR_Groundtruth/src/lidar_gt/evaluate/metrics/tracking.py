"""Tracking metrics via py-motmetrics.

Inputs: GT + predictions in the common per-frame schema. We restrict to one
class at a time (default 'Car') and feed motmetrics one frame at a time.

motmetrics expects:
    acc.update(oids, hids, distances)
  oids: 1D array of GT object IDs at this frame.
  hids: 1D array of hypothesis (predicted) IDs at this frame.
  distances: (len(oids), len(hids)) matrix; entry is np.nan if pair is too far,
             else a cost (0 = perfect match, larger = worse). We use
             1 - IoU as the cost so motmetrics' 'iou' fields render naturally.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from .iou import bev_iou


def evaluate_tracking_class(
    preds: Dict[str, dict],
    gt: Dict[str, dict],
    *,
    class_name: str = "Car",
    iou_threshold: float = 0.5,
    max_range: float = 75.0,
    min_pred_score: float = 0.0,
) -> dict:
    """Return tracking metrics for one class.

    iou_threshold sets the cost cutoff: pairs with IoU < threshold are 'np.nan'
    (not associable). motmetrics uses 0.5 by default for AP-like comparisons.

    min_pred_score filters predictions below this score before tracking eval.
    Tracking metrics evaluate ONE operating point (unlike detection AP which
    integrates the full P-R curve); without a score floor, low-confidence
    predictions inflate FPs and drive MOTA negative.
    """
    try:
        import motmetrics as mm
    except ImportError as e:
        raise RuntimeError(
            "py-motmetrics not installed. In the ms3d env: `pip install motmetrics`."
        ) from e

    acc = mm.MOTAccumulator(auto_id=False)
    frame_ids = sorted(gt.keys())
    for fid in frame_ids:
        gt_entry = gt[fid]
        pred_entry = preds.get(fid)

        # Subset to class + max range.
        g_mask = np.array(
            [c == class_name for c in gt_entry["classes"]], dtype=bool
        ) if gt_entry["boxes"].shape[0] > 0 else np.zeros(0, dtype=bool)
        g_boxes = gt_entry["boxes"][g_mask]
        g_tids = gt_entry["track_ids"][g_mask] if g_mask.any() else \
            np.zeros(0, dtype=np.int64)
        if g_boxes.shape[0] > 0:
            r = np.linalg.norm(g_boxes[:, :2], axis=1)
            keep = r <= max_range
            g_boxes = g_boxes[keep]
            g_tids = g_tids[keep]

        if pred_entry is None:
            acc.update(
                g_tids.tolist(), [], np.zeros((g_tids.size, 0)),
                frameid=int(fid) if fid.isdigit() else hash(fid),
            )
            continue
        p_mask = np.array(
            [c == class_name for c in pred_entry["classes"]], dtype=bool
        ) if pred_entry["boxes"].shape[0] > 0 else np.zeros(0, dtype=bool)
        if min_pred_score > 0 and pred_entry["scores"].size > 0:
            p_mask &= pred_entry["scores"] >= min_pred_score
        p_boxes = pred_entry["boxes"][p_mask]
        p_tids = pred_entry["track_ids"][p_mask] if p_mask.any() else \
            np.zeros(0, dtype=np.int64)
        # Predictions without a tracker (track_id = -1) are unusable for tracking
        # metrics — drop them so motmetrics doesn't see "-1" as a real ID.
        valid_p = p_tids >= 0
        p_boxes = p_boxes[valid_p]
        p_tids = p_tids[valid_p]
        if p_boxes.shape[0] > 0:
            r = np.linalg.norm(p_boxes[:, :2], axis=1)
            keep = r <= max_range
            p_boxes = p_boxes[keep]
            p_tids = p_tids[keep]

        if g_boxes.shape[0] == 0 and p_boxes.shape[0] == 0:
            continue

        if g_boxes.shape[0] == 0 or p_boxes.shape[0] == 0:
            cost = np.zeros((g_boxes.shape[0], p_boxes.shape[0]))
        else:
            iou = bev_iou(g_boxes, p_boxes)
            cost = 1.0 - iou
            cost[iou < iou_threshold] = np.nan

        acc.update(
            g_tids.tolist(),
            p_tids.tolist(),
            cost,
            frameid=int(fid) if fid.isdigit() else hash(fid),
        )

    mh = mm.metrics.create()
    metrics = mh.compute(
        acc,
        metrics=[
            "num_frames", "num_objects", "num_predictions",
            "mota", "motp", "idf1",
            "num_switches", "num_fragmentations",
            "mostly_tracked", "partially_tracked", "mostly_lost",
            "num_false_positives", "num_misses",
            "precision", "recall",
        ],
        name="acc",
    )
    row = metrics.iloc[0].to_dict()

    n_gt_tracks = int(row["mostly_tracked"] + row["partially_tracked"] + row["mostly_lost"])
    n_recovered_50 = int(row["mostly_tracked"] + row["partially_tracked"])

    return {
        "class": class_name,
        "iou_threshold": iou_threshold,
        "n_frames": int(row["num_frames"]),
        "n_gt_boxes": int(row["num_objects"]),
        "n_pred_boxes": int(row["num_predictions"]),
        "MOTA": _safe(row["mota"]),
        "MOTP": _safe(1.0 - row["motp"]) if not np.isnan(row["motp"]) else float("nan"),
        # motmetrics returns motp as average COST (1-IoU); flip to a higher-is-better quantity
        "IDF1": _safe(row["idf1"]),
        "ID_switches": int(row["num_switches"]),
        "Fragmentations": int(row["num_fragmentations"]),
        "mostly_tracked": int(row["mostly_tracked"]),
        "partially_tracked": int(row["partially_tracked"]),
        "mostly_lost": int(row["mostly_lost"]),
        "track_recall_50": (n_recovered_50 / n_gt_tracks) if n_gt_tracks > 0 else float("nan"),
        "num_FP": int(row["num_false_positives"]),
        "num_FN": int(row["num_misses"]),
        "precision_perframe": _safe(row["precision"]),
        "recall_perframe": _safe(row["recall"]),
    }


def _safe(x) -> float:
    return float(x) if x is not None and not (isinstance(x, float) and np.isnan(x)) else float("nan")
