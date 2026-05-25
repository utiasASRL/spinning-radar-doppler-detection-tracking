"""Re-render two BEV videos with the bev.py patch + box-range filter:
  - ms3d_plus sweep winner          (no refiner)
  - ms3d_plus sweep winner + xyz_refiner

Box-range filter: drop any prediction or GT box with |x|>80 or |y|>80
purely for visualization (does NOT affect scoring).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/src")

from lidar_gt.datasets.boreas import load_boreas_points
from lidar_gt.evaluate import gt_loader, post_track, pred_adapters
from lidar_gt.postprocess.classical_track_refiner import refine_tracked_preds
from lidar_gt.viz.bev import render_bev

GT_ROOT = "/raid/exi/boreas-objects-v1"
PRED_PKL = "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/tools/cfgs/target_custom/label_generation/round1_objects/ms3d_plus/ps_labels/final_ps_dict.pkl"
VIDEOS_ROOT = Path("/raid/exi/eval/boreas_objects_v1/videos/phase5_sweep")
MIN_SCORE = 0.5
BEV_LIM = 80.0
FPS = 5


def filter_within(boxes, *aux, lim=BEV_LIM):
    """Keep boxes with |x|<=lim AND |y|<=lim. aux is parallel arrays to also filter."""
    if boxes.shape[0] == 0:
        return (boxes, *aux)
    mask = (np.abs(boxes[:, 0]) <= lim) & (np.abs(boxes[:, 1]) <= lim)
    out = (boxes[mask],)
    for a in aux:
        if a is None:
            out += (None,)
        elif isinstance(a, list):
            out += ([a[i] for i in range(len(a)) if mask[i]],)
        else:
            out += (a[mask],)
    return out


def render(model_name: str, preds: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(exist_ok=True)
    # Wipe old frames if any
    for old in frames_dir.glob("*.jpg"):
        old.unlink()
    video_path = out_dir / f"{model_name}_vs_gt.mp4"

    gt = gt_loader.load_gt(GT_ROOT, split="labelled", label_kind="tracking")
    frames = sorted(set(gt.keys()) & set(preds.keys()), key=lambda s: int(s))
    print(f"[render {model_name}] {len(frames)} frames", flush=True)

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

        pr_boxes, pr_scores, pr_tids = filter_within(pr_boxes, pr_scores, pr_tids)

        gt_entry = gt[fid]
        if gt_entry["boxes"].shape[0] > 0:
            gmask = gt_entry["classes"] == "Car"
            gt_boxes = gt_entry["boxes"][gmask]
            gt_tids = gt_entry["track_ids"][gmask].tolist() if gmask.any() else []
        else:
            gt_boxes = np.zeros((0, 7), dtype=np.float32)
            gt_tids = []
        gt_boxes, gt_tids = filter_within(gt_boxes, gt_tids)

        bev_pr = render_bev(
            points=pts, bboxes_3d=pr_boxes, scores=pr_scores, track_ids=pr_tids,
            xlim=(-BEV_LIM, BEV_LIM), ylim=(-BEV_LIM, BEV_LIM),
            title=f"PRED {model_name}  frame {fid}",
        )
        bev_gt = render_bev(
            points=pts, bboxes_3d=gt_boxes, scores=None, track_ids=gt_tids,
            xlim=(-BEV_LIM, BEV_LIM), ylim=(-BEV_LIM, BEV_LIM),
            title=f"GT  frame {fid}",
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
        print(f"[render {model_name}] no frames", flush=True)
        return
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
    print(f"[render {model_name}] ffmpeg -> {video_path}", flush=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    list_file.unlink(missing_ok=True)
    print(f"[render {model_name}] done", flush=True)


def main():
    print("[render] loading ms3d_plus preds + applying sweep tracker", flush=True)
    preds_raw = pred_adapters.load("ms3d_pkl", PRED_PKL, shift_z=2.0)
    tracked = post_track.apply_simpletrack(
        preds_raw, gt_root=GT_ROOT, classes=("Car",),
        min_birth_score=0.7, dist_threshold=4.0,
        override_existing=True,
    )

    print("[render] rendering NO-refiner variant", flush=True)
    render("ms3d_plus_baseline_sweep_winner",
           tracked,
           VIDEOS_ROOT / "ms3d_plus_baseline_sweep_winner")

    print("[render] applying xyz refiner", flush=True)
    refined = refine_tracked_preds(tracked, classes=("Car",), smoothing=0.02,
                                   do_xyz=True, do_size=False, do_yaw=False)
    print("[render] rendering REFINER variant", flush=True)
    render("ms3d_plus_sweep_winner_xyz_refiner",
           refined,
           VIDEOS_ROOT / "ms3d_plus_sweep_winner_xyz_refiner")


if __name__ == "__main__":
    main()
