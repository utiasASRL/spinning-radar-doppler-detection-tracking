"""BEV AP evaluation for radar detection.

Pure BEV metric (not 3D): predictions are matched to GT by bird's-eye-view IoU
(reusing lidar_gt.util.geometry.bev_iou), which is the honest measure for a radar
model that has no real z/height. Ignore boxes (MS3D class-sign = -1) suppress false
positives: a prediction overlapping only an ignore box counts as neither TP nor FP.
"""
from __future__ import annotations
from typing import List, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader

from lidar_gt.boxes import Boxes
from lidar_gt.util.geometry import bev_iou
from ..data.dataset import collate

Frame = Tuple[Boxes, Boxes, Boxes]  # (pred, gt_positive, gt_ignore)


def _ap_all_point(recalls: List[float], precisions: List[float]) -> float:
    """VOC all-point AP: area under the monotonic-envelope precision-recall curve."""
    if not recalls:
        return 0.0
    recall = np.concatenate([[0.0], recalls, [recalls[-1]]])
    precision = np.concatenate([[0.0], precisions, [0.0]])
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    steps = np.where(recall[1:] != recall[:-1])[0] + 1
    return float(np.sum((recall[steps] - recall[steps - 1]) * precision[steps]))


def bev_ap(frames: List[Frame], iou_thr: float = 0.5) -> dict:
    """Compute BEV AP over frames at one IoU threshold."""
    num_gt = sum(len(gt_pos) for _, gt_pos, _ in frames)
    entries = []  # (score, is_tp, is_ignored)
    for pred, gt_pos, gt_ignore in frames:
        if len(pred) == 0:
            continue
        order = np.argsort(-pred.scores)
        pred_corners = pred.corners_bev()
        gt_pos_corners = gt_pos.corners_bev() if len(gt_pos) else None
        gt_ignore_corners = gt_ignore.corners_bev() if len(gt_ignore) else None
        matched = set()
        for pred_i in order:
            is_tp = False
            if gt_pos_corners is not None:
                iou = bev_iou(pred_corners[pred_i:pred_i + 1], gt_pos_corners)[0]
                best = int(iou.argmax())
                if iou[best] >= iou_thr and best not in matched:
                    matched.add(best); is_tp = True
            is_ignored = False
            if not is_tp and gt_ignore_corners is not None:
                is_ignored = bev_iou(pred_corners[pred_i:pred_i + 1], gt_ignore_corners)[0].max() >= iou_thr
            entries.append((float(pred.scores[pred_i]), is_tp, is_ignored))

    entries.sort(key=lambda entry: -entry[0])
    tp_count = fp_count = 0
    recalls, precisions = [], []
    for _, is_tp, is_ignored in entries:
        if is_ignored and not is_tp:
            continue  # prediction on an ignore region: neither TP nor FP
        tp_count += int(is_tp); fp_count += int(not is_tp)
        recalls.append(tp_count / max(num_gt, 1))
        precisions.append(tp_count / max(tp_count + fp_count, 1))
    return {"AP": _ap_all_point(recalls, precisions), "tp": tp_count, "fp": fp_count,
            "n_gt": num_gt, "rec": recalls, "prec": precisions}


class Evaluator:
    def __init__(self, model, dataset, *, score_thr: float = 0.05, batch_size: int = 4,
                 device: str = None, num_workers: int = 0, loader_spawn: bool = False,
                 seq_names=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)  # otherwise predict() runs the CNN on CPU
        self.dataset = dataset
        self.score_thr = score_thr
        self.batch_size = batch_size
        self.num_workers = num_workers      # frame decode dominates wall time at 0 workers
        self.loader_spawn = loader_spawn    # spawn for fork-unsafe cv2 builds (cluster module)
        self.seq_names = seq_names          # clip index -> sequence name, for dump_csv only

    @torch.no_grad()
    def _frames(self, with_meta: bool = False):
        self.model.eval()
        kwargs = {}
        if self.num_workers > 0 and self.loader_spawn:
            kwargs = dict(multiprocessing_context="spawn")
        loader = DataLoader(self.dataset, batch_size=self.batch_size, collate_fn=collate,
                            num_workers=self.num_workers, **kwargs)
        frames, meta = [], []
        for batch in loader:
            preds = self.model.predict(batch["image"], score_thr=self.score_thr)
            for bi, pred in enumerate(preds):
                boxes, ignore = batch["boxes"][bi], batch["ignore"][bi]
                frames.append((pred, boxes[~ignore], boxes[ignore]))
                if with_meta:
                    meta.append((batch["clip"][bi], batch["frame_id"][bi]))
        return (frames, meta) if with_meta else frames

    def evaluate(self, iou_thrs=(0.3, 0.5, 0.7), dump_csv: str = None) -> dict:
        """AP at each IoU threshold. With `dump_csv`, the same forward pass also writes
        every prediction to disk — tracking consumes those boxes, and re-running inference
        just to get them back would cost another full pass over the split."""
        if dump_csv is None:
            return {iou_thr: bev_ap(self._frames(), iou_thr) for iou_thr in iou_thrs}
        frames, meta = self._frames(with_meta=True)
        self._write_detections(dump_csv, frames, meta)
        return {iou_thr: bev_ap(frames, iou_thr) for iou_thr in iou_thrs}

    def _write_detections(self, path: str, frames, meta) -> int:
        """Predictions as a radar-frame CSV, one row per box.

        Column NAMES follow the transfer stage's radar CSV (minus track_id/velocity,
        which tracking adds), but note one difference that silently corrupts headings if
        assumed away: `yaw` here is STANDARD CCW, straight off `Boxes`, whereas the
        transfer CSV stores the negated boreas (phi_ol) convention and `CsvRadarLabeler`
        flips it on read. Readers of this file must NOT apply that flip."""
        import os
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        n = 0
        with open(path, "w") as f:
            f.write("seq,frame,x,y,z,l,w,h,yaw,score\n")
            for (pred, _, _), (clip_idx, frame_id) in zip(frames, meta):
                seq = self.seq_names[clip_idx] if self.seq_names else str(clip_idx)
                for i in range(len(pred)):
                    x, y, z, l, w, h, yaw = pred.boxes[i]
                    f.write(f"{seq},{frame_id},{x!r},{y!r},{z!r},{l!r},{w!r},{h!r},"
                            f"{yaw!r},{float(pred.scores[i])!r}\n")
                    n += 1
        return n
