"""End-to-end orchestrator: GT + predictions -> result dict.

A 'run' is one (model, pred-source) being evaluated against the boreas-objects-v1
GT. The result dict is what gets persisted to JSON and rendered by report.py.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Sequence

from . import gt_loader, post_track, pred_adapters
from .metrics import detection as det_metrics
from .metrics import tracking as trk_metrics


def evaluate_run(
    *,
    gt_root: str,
    pred_format: str,
    pred_path: str,
    pred_kwargs: Optional[dict] = None,
    classes: Sequence[str] = ("Car",),
    iou_thresholds: Sequence[float] = (0.25, 0.5, 0.7),
    dist_thresholds: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
    range_bins: Sequence = ((0.0, 30.0), (30.0, 50.0), (50.0, 75.0)),
    do_detection: bool = True,
    do_tracking: bool = True,
    tracking_iou_threshold: float = 0.5,
    min_pred_score: float = 0.0,
    tracking_min_pred_score: float = 0.3,
    apply_tracker: Optional[str] = None,
    apply_tracker_kwargs: Optional[dict] = None,
    restrict_to_pred_frames: bool = True,
    model_name: str = "(unnamed)",
) -> dict:
    """
    restrict_to_pred_frames: when True (default), score only over the
        intersection of GT frames and predicted frames. Use False to score
        against ALL labelled GT frames — missing predictions count as
        all-misses on those frames (only sensible when a model is expected
        to cover every labelled frame).
    """
    t0 = time.time()

    # GT: load both label kinds — detection eval uses labels_detection,
    # tracking eval uses labels_tracking.
    gt_det_full = gt_loader.load_gt(gt_root, split="labelled", label_kind="detection") if do_detection else {}
    gt_trk_full = gt_loader.load_gt(gt_root, split="labelled", label_kind="tracking") if do_tracking else {}
    full_frame_ids = list((gt_det_full or gt_trk_full).keys())
    t_gt = time.time() - t0

    t1 = time.time()
    pred_kwargs = pred_kwargs or {}
    if pred_format == "per_frame_json":
        pred_kwargs.setdefault("frame_id_whitelist", set(full_frame_ids))
    preds = pred_adapters.load(pred_format, pred_path, **pred_kwargs)
    t_pred = time.time() - t1

    if restrict_to_pred_frames:
        scoring_ids = [f for f in full_frame_ids if f in preds]
        gt_det = {f: gt_det_full[f] for f in scoring_ids} if do_detection else {}
        gt_trk = {f: gt_trk_full[f] for f in scoring_ids} if do_tracking else {}
        frame_ids = scoring_ids
    else:
        gt_det, gt_trk, frame_ids = gt_det_full, gt_trk_full, full_frame_ids

    coverage = len(frame_ids) / max(len(full_frame_ids), 1)

    # Optional post-hoc tracker (e.g. add SimpleTrack to a model that has none).
    tracker_applied = None
    if apply_tracker:
        t_trk = time.time()
        if apply_tracker == "simpletrack":
            preds = post_track.apply_simpletrack(
                preds,
                gt_root=gt_root,
                classes=tuple(classes),
                **(apply_tracker_kwargs or {}),
            )
            tracker_applied = "simpletrack"
        else:
            raise ValueError(f"unknown apply_tracker {apply_tracker!r}")
        t_apply_tracker = time.time() - t_trk
    else:
        t_apply_tracker = 0.0

    result = {
        "model": model_name,
        "gt_root": gt_root,
        "pred_format": pred_format,
        "pred_path": str(pred_path),
        "n_gt_frames": len(frame_ids),
        "n_pred_frames": len(preds),
        "frame_coverage": coverage,
        "min_pred_score": float(min_pred_score),
        "classes": list(classes),
        "tracker_applied": tracker_applied,
        "timings_s": {"load_gt": t_gt, "load_pred": t_pred,
                      "apply_tracker": t_apply_tracker},
        "detection": {},
        "tracking": {},
    }

    if do_detection:
        for cls in classes:
            t = time.time()
            r = det_metrics.evaluate_detection_class(
                preds=preds, gt=gt_det,
                class_name=cls,
                iou_thresholds=tuple(iou_thresholds),
                dist_thresholds=tuple(dist_thresholds),
                range_bins=tuple(tuple(b) for b in range_bins),
                ignore_classes=("Misc",),
                min_pred_score=min_pred_score,
            )
            r["seconds"] = time.time() - t
            result["detection"][cls] = r

    if do_tracking:
        # Skip tracking eval if predictions carry no track ids (no model tracker).
        any_tids = any(
            (v["track_ids"] >= 0).any() for v in preds.values()
            if v["track_ids"].size > 0
        )
        result["tracking_skipped_reason"] = None
        if not any_tids:
            result["tracking_skipped_reason"] = (
                "predictions carry no track_ids (model has no tracker); "
                "tracking metrics undefined")
        else:
            for cls in classes:
                t = time.time()
                r = trk_metrics.evaluate_tracking_class(
                    preds=preds, gt=gt_trk,
                    class_name=cls,
                    iou_threshold=tracking_iou_threshold,
                    min_pred_score=tracking_min_pred_score,
                )
                r["seconds"] = time.time() - t
                result["tracking"][cls] = r

    result["total_seconds"] = time.time() - t0
    return result
