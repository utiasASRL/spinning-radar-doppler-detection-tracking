"""Per-frame matching of predictions to ground truth.

Two strategies, both wrapping scipy's Hungarian assignment:
  - 'iou'  : maximise BEV IoU subject to threshold (KITTI/Waymo convention).
  - 'dist' : minimise centre distance subject to threshold (nuScenes convention).

Returns numpy arrays of indices that the metric layer can aggregate over many
frames.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .iou import bev_iou, center_distance_2d


def match_frame(
    pred_boxes: np.ndarray,
    gt_boxes: np.ndarray,
    *,
    method: str = "iou",
    threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One-shot 1:1 matcher.

    Returns:
      matched_pairs : (K, 2) array of (pred_idx, gt_idx).
      unmatched_pred: (Np-K,) indices of preds with no GT match (FPs once scored).
      unmatched_gt  : (Ng-K,) indices of GTs with no pred match (FNs).
      affinities    : (K,) the IoU or -distance value at each match (useful for diagnostics).
    """
    n_p, n_g = pred_boxes.shape[0], gt_boxes.shape[0]
    if n_p == 0 or n_g == 0:
        return (
            np.zeros((0, 2), dtype=np.int64),
            np.arange(n_p, dtype=np.int64),
            np.arange(n_g, dtype=np.int64),
            np.zeros(0, dtype=np.float32),
        )

    if method == "iou":
        affinity = bev_iou(pred_boxes, gt_boxes)
        # Hungarian minimises cost -> negate
        valid_mask = affinity >= threshold
        cost = -affinity.copy()
        # Make invalid pairs prohibitively expensive
        cost[~valid_mask] = 1e6
    elif method == "dist":
        dist = center_distance_2d(pred_boxes, gt_boxes)
        valid_mask = dist <= threshold
        cost = dist.copy()
        cost[~valid_mask] = 1e6
        affinity = -dist  # so "higher = better" remains the convention
    else:
        raise ValueError(f"unknown method {method!r}")

    rows, cols = linear_sum_assignment(cost)
    pairs = []
    affs = []
    for r, c in zip(rows, cols):
        if valid_mask[r, c]:
            pairs.append((int(r), int(c)))
            affs.append(float(affinity[r, c]))

    matched = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    matched_p = set(matched[:, 0].tolist())
    matched_g = set(matched[:, 1].tolist())
    unmatched_p = np.array(sorted(set(range(n_p)) - matched_p), dtype=np.int64)
    unmatched_g = np.array(sorted(set(range(n_g)) - matched_g), dtype=np.int64)
    return matched, unmatched_p, unmatched_g, np.array(affs, dtype=np.float32)
