"""Generate paper-fidelity ensemble variants of one of our mmdet3d detectors.

For each frame, runs the detector multiple times with:
  sweeps in {1, 2, 4} (multi-sweep accumulation level)
  tta   in {off, on}     (random world flip + rotation applied to input points)

Total: 6 variants per detector per frame, matching MS3D++'s `--sweeps` × `--use_tta`
recipe.

Outputs one OpenPCDet-style result.pkl per (sweeps, tta) combination, ready to
drop into MS3D++'s `ensemble_detections.txt`.

We deliberately do NOT call into the mmdet3d Inferencer at the per-variant
level — instead we re-use our existing detector adapter so the same model
instance is loaded once and reused across 6 variants × N frames.

CLI:
    python -m lidar_gt.adapters.tta_variants \\
        --seq /raid/exi/boreas-2024-12-04-11-45 \\
        --model pointpillars_waymo_d5_car \\
        --out-dir /raid/exi/ms3d_workdir/external_dets/pp_waymo \\
        --max-frames 200
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

from lidar_gt.adapters.ms3d_pp_waymo import _class_id, _map_class_name
from lidar_gt.datasets.boreas import BoreasSequence, load_boreas_points
from lidar_gt.detectors.mmdet3d_lidar import MMDet3DLidarDetector
from lidar_gt.detectors.registry import get as registry_get


# Same convention as ms3d_pp_waymo.py
_SHIFT_COOR = np.array([0.0, 0.0, 2.0], dtype=np.float32)


def _apply_tta(points: np.ndarray, rng: np.random.Generator) -> tuple:
    """Apply random world flip (x and/or y) + random rotation about z.
    Returns (augmented_points, undo_fn) where undo_fn(boxes_7) reverses it
    on (N,7) lidar boxes [x,y,z,dx,dy,dz,yaw]."""
    pts = points.copy()
    flip_x = rng.random() < 0.5
    flip_y = rng.random() < 0.5
    yaw = float(rng.uniform(-np.pi / 4, np.pi / 4))

    if flip_x:
        pts[:, 1] *= -1  # flip along x-axis (y -> -y)
    if flip_y:
        pts[:, 0] *= -1  # flip along y-axis (x -> -x)
    c, s = np.cos(yaw), np.sin(yaw)
    if pts.shape[1] >= 3:
        x, y = pts[:, 0].copy(), pts[:, 1].copy()
        pts[:, 0] = c * x - s * y
        pts[:, 1] = s * x + c * y

    def undo(boxes: np.ndarray) -> np.ndarray:
        if len(boxes) == 0:
            return boxes
        b = boxes.copy()
        # Undo rotation
        c2, s2 = np.cos(-yaw), np.sin(-yaw)
        x, y = b[:, 0].copy(), b[:, 1].copy()
        b[:, 0] = c2 * x - s2 * y
        b[:, 1] = s2 * x + c2 * y
        b[:, 6] -= yaw
        # Undo flip y (x-axis flip): x -> -x, yaw -> pi - yaw
        if flip_y:
            b[:, 0] *= -1
            b[:, 6] = np.pi - b[:, 6]
        # Undo flip x (y-axis flip): y -> -y, yaw -> -yaw
        if flip_x:
            b[:, 1] *= -1
            b[:, 6] = -b[:, 6]
        return b

    return pts, undo


def _detections_to_result_dict(detections, frame_id: str) -> dict:
    boxes = detections.bboxes_3d.copy()
    if boxes.size:
        boxes[:, :3] += _SHIFT_COOR
    names_raw = detections.label_names or ["car"] * len(detections.scores)
    names = np.array([_map_class_name(n) for n in names_raw], dtype=object)
    labels = np.array([_class_id(n) for n in names], dtype=np.int64)
    return {
        "frame_id": str(frame_id),
        "name": names,
        "score": detections.scores.astype(np.float32),
        "boxes_lidar": boxes.astype(np.float32),
        "pred_labels": labels,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq", required=True)
    p.add_argument("--model", required=True, help="Registry name (e.g. pointpillars_waymo_d5_car)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--sweeps", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--mmdet3d-root", type=str,
                   default="/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/mmdetection3d")
    p.add_argument("--weights-dir", type=str,
                   default="/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/weights")
    p.add_argument("--score-thr", type=float, default=0.1)
    args = p.parse_args()

    seq = BoreasSequence(args.seq)
    spec = registry_get(args.model)
    detector = MMDet3DLidarDetector(
        model_name=args.model,
        mmdet3d_root=args.mmdet3d_root,
        weights_dir=args.weights_dir,
        device="cuda:0",
    )

    n_total = len(seq)
    start = max(0, int(args.start_frame))
    end = n_total if args.max_frames is None else min(n_total, start + int(args.max_frames))
    n = end - start
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # One result.pkl per (sweeps, tta) combination
    variants = [(s, t) for s in args.sweeps for t in (0, 1)]
    results: dict = {(s, t): [] for s, t in variants}
    rng = np.random.default_rng(seed=42)

    # Use the model's spec.load_dim as the target_dim for point loading
    target_dim = spec.load_dim
    pcd_range = spec.point_cloud_range or (-54.0, -54.0, -5.0, 54.0, 54.0, 3.0)

    for j in range(n):
        i = start + j
        sample = seq.get(i)
        if (j + 1) % 20 == 0:
            print(f"  frame {j+1}/{n}")
        for sweeps in args.sweeps:
            # Load accumulated sweeps (or single sweep)
            if sweeps > 1 and seq.has_poses():
                pts = seq.accumulated_sweeps(
                    frame_index=i, num_sweeps=sweeps,
                    target_dim=target_dim, pcd_range=pcd_range,
                    max_points=400_000)
            else:
                pts = load_boreas_points(sample.lidar_path, use_dim=target_dim)

            for tta in (0, 1):
                if tta == 1:
                    pts_in, undo = _apply_tta(pts, rng)
                else:
                    pts_in, undo = pts, lambda b: b
                det = detector(points=pts_in.astype(np.float32))
                det = det.filter_by_score(args.score_thr)
                # Apply class filter (vehicle classes only)
                if spec.classes_keep:
                    det = det.filter_by_label_name(spec.classes_keep)
                # Un-augment boxes
                if len(det) > 0:
                    new_boxes = undo(det.bboxes_3d.copy())
                    det.bboxes_3d = new_boxes
                results[(sweeps, tta)].append(
                    _detections_to_result_dict(det, sample.frame_id))

    # Write one pkl per variant
    written = []
    for (sweeps, tta), entries in results.items():
        tag = "rwf_rwr" if tta else "notta"
        out_pkl = out_dir / f"{args.model}__sweeps{sweeps}_{tag}.pkl"
        with open(out_pkl, "wb") as f:
            pickle.dump(entries, f)
        total_boxes = sum(len(e["name"]) for e in entries)
        print(f"[tta_variants] wrote {out_pkl}  ({len(entries)} frames, {total_boxes} boxes)")
        written.append(str(out_pkl))
    print("\n".join(written))


if __name__ == "__main__":
    sys.exit(main())
