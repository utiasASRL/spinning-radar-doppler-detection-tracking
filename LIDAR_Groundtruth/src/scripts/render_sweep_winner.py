"""Render BEV pred-vs-GT video for the SimpleTrack sweep winner:
ms3d_plus_baseline @ birth=0.7, dist=4.0, score=0.5.

Applies post-hoc SimpleTrack with those params to MS3D's final_ps_dict,
then renders 2-panel BEV video.
"""
from __future__ import annotations

import pickle
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/src")

from lidar_gt.datasets.boreas import load_boreas_points
from lidar_gt.evaluate import gt_loader, post_track, pred_adapters
from lidar_gt.viz.bev import render_bev

GT_ROOT = "/raid/exi/boreas-objects-v1"
PRED_PKL = "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/tools/cfgs/target_custom/label_generation/round1_objects/ms3d_plus/ps_labels/final_ps_dict.pkl"
OUT_DIR = Path("/raid/exi/eval/boreas_objects_v1/videos/phase5_sweep/ms3d_plus_baseline_sweep_winner")
MODEL_NAME = "ms3d_plus_baseline_sweep_winner"
FPS = 5
MIN_SCORE = 0.5  # tracking_min_pred_score (also our display floor)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames_dir = OUT_DIR / "frames"
    frames_dir.mkdir(exist_ok=True)
    video_path = OUT_DIR / f"{MODEL_NAME}_vs_gt.mp4"

    print(f"[render] loading GT + preds", flush=True)
    gt = gt_loader.load_gt(GT_ROOT, split="labelled", label_kind="tracking")
    preds = pred_adapters.load("ms3d_pkl", PRED_PKL, shift_z=2.0)

    print(f"[render] applying SimpleTrack with birth=0.7 dist=4.0 score>=0.5", flush=True)
    preds = post_track.apply_simpletrack(
        preds, gt_root=GT_ROOT, classes=("Car",),
        min_birth_score=0.7, dist_threshold=4.0,
        override_existing=True,
    )

    frames = sorted(set(gt.keys()) & set(preds.keys()), key=lambda s: int(s))
    print(f"[render] {len(frames)} frames", flush=True)

    lidar_root = Path(GT_ROOT) / "lidar"
    for n, fid in enumerate(frames, 1):
        bin_path = lidar_root / f"{fid}.bin"
        if not bin_path.is_file():
            continue
        pts = load_boreas_points(bin_path, use_dim=4)

        pr = preds[fid]
        if pr["boxes"].shape[0] > 0:
            mask = (pr["classes"] == "Car") & (pr["scores"] >= MIN_SCORE)
            pr_boxes = pr["boxes"][mask]
            pr_scores = pr["scores"][mask]
            pr_tids = pr["track_ids"][mask].tolist() if mask.any() else []
        else:
            pr_boxes = np.zeros((0, 7), dtype=np.float32)
            pr_scores = np.zeros(0, dtype=np.float32)
            pr_tids = []

        gt_entry = gt[fid]
        if gt_entry["boxes"].shape[0] > 0:
            gmask = gt_entry["classes"] == "Car"
            gt_boxes = gt_entry["boxes"][gmask]
            gt_tids = gt_entry["track_ids"][gmask].tolist() if gmask.any() else []
        else:
            gt_boxes = np.zeros((0, 7), dtype=np.float32)
            gt_tids = []

        bev_pr = render_bev(
            points=pts, bboxes_3d=pr_boxes, scores=pr_scores, track_ids=pr_tids,
            xlim=(-80, 80), ylim=(-80, 80),
            title=f"PRED ms3d_plus@sweep_winner  frame {fid}  ({len(pr_boxes)} boxes)",
        )
        bev_gt = render_bev(
            points=pts, bboxes_3d=gt_boxes, scores=None, track_ids=gt_tids,
            xlim=(-80, 80), ylim=(-80, 80),
            title=f"GT  frame {fid}  ({len(gt_boxes)} boxes)",
        )
        if bev_pr.shape != bev_gt.shape:
            h = min(bev_pr.shape[0], bev_gt.shape[0])
            bev_pr = bev_pr[:h]; bev_gt = bev_gt[:h]
        combined = np.hstack([bev_pr, bev_gt])
        cv2.imwrite(str(frames_dir / f"{fid}.jpg"),
                    cv2.cvtColor(combined, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        if n % 50 == 0:
            print(f"  [{n}/{len(frames)}] {fid}", flush=True)

    jpg_files = sorted(frames_dir.glob("*.jpg"))
    if not jpg_files:
        print("[render] no frames produced, abort", flush=True)
        return 1
    list_file = frames_dir / "_inputs.txt"
    with open(list_file, "w") as f:
        for fr in jpg_files:
            f.write(f"file '{fr.name}'\n")
            f.write(f"duration {1.0/FPS:.6f}\n")
        f.write(f"file '{jpg_files[-1].name}'\n")

    cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0",
           "-i", str(list_file),
           "-vsync", "vfr", "-pix_fmt", "yuv420p",
           "-c:v", "libx264", "-preset", "medium", "-crf", "20",
           str(video_path)]
    print(f"[render] ffmpeg -> {video_path}", flush=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    list_file.unlink(missing_ok=True)
    print(f"[render] done: {video_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
