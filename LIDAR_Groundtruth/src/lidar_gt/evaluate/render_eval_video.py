"""Side-by-side BEV video: predictions vs ground truth, per evaluated model.

Renders each frame as a 2-panel image (left = predicted boxes on lidar BEV,
right = GT boxes on the same lidar), then stitches the frames into mp4.

Used for visual sanity-check alongside the numeric eval — confirms that the
metrics aren't lying.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from lidar_gt.datasets.boreas import load_boreas_points
from lidar_gt.viz.bev import render_bev
from . import gt_loader, pred_adapters


def render_eval_video(
    gt_root: str | Path,
    pred_path: str | Path,
    pred_format: str,
    out_dir: str | Path,
    *,
    model_name: str = "model",
    frame_id_list: Optional[Sequence[str]] = None,
    class_name: str = "Car",
    bev_xy_lim: tuple = (-80, 80),
    fps: int = 5,
    min_pred_score: float = 0.3,
    yaw_offset_rad: float = 0.0,
    write_video: bool = True,
) -> dict:
    """Render and (optionally) stitch a 2-panel comparison video.

    Returns: dict with paths to the frames dir + video.
    """
    out_dir = Path(out_dir)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / f"{model_name}_vs_gt.mp4"

    gt = gt_loader.load_gt(gt_root, split="labelled", label_kind="detection")
    pred_kwargs = {}
    if pred_format == "per_frame_json":
        pred_kwargs["frame_id_whitelist"] = set(gt.keys())
        if yaw_offset_rad != 0:
            pred_kwargs["yaw_offset_rad"] = yaw_offset_rad
    elif pred_format in ("ms3d_pkl", "openpcdet_pkl"):
        # SHIFT_COOR z=+2 undo is the default in those adapters; expose if needed.
        pass
    preds = pred_adapters.load(pred_format, str(pred_path), **pred_kwargs)

    frames = sorted(set(gt.keys()) & set(preds.keys()), key=lambda s: int(s))
    if frame_id_list is not None:
        wl = set(map(str, frame_id_list))
        frames = [f for f in frames if f in wl]
    print(f"[render_eval_video] {model_name}: {len(frames)} frames")

    lidar_root = Path(gt_root) / "lidar"
    for n, fid in enumerate(frames, 1):
        bin_path = lidar_root / f"{fid}.bin"
        if not bin_path.is_file():
            continue
        pts = load_boreas_points(bin_path, use_dim=4)

        # Predictions: Car only, score >= threshold.
        pr = preds[fid]
        if pr["boxes"].shape[0] > 0:
            mask = (pr["classes"] == class_name) & (pr["scores"] >= min_pred_score)
            pr_boxes = pr["boxes"][mask]
            pr_scores = pr["scores"][mask]
            pr_tids = pr["track_ids"][mask].tolist() if mask.any() else []
        else:
            pr_boxes = np.zeros((0, 7), dtype=np.float32)
            pr_scores = np.zeros(0, dtype=np.float32)
            pr_tids = []

        # GT: same class.
        gt_entry = gt[fid]
        if gt_entry["boxes"].shape[0] > 0:
            gmask = gt_entry["classes"] == class_name
            gt_boxes = gt_entry["boxes"][gmask]
            gt_tids = gt_entry["track_ids"][gmask].tolist() if gmask.any() else []
        else:
            gt_boxes = np.zeros((0, 7), dtype=np.float32)
            gt_tids = []

        bev_pr = render_bev(
            points=pts, bboxes_3d=pr_boxes, scores=pr_scores, track_ids=pr_tids,
            xlim=bev_xy_lim, ylim=bev_xy_lim,
            title=f"PRED {model_name}  frame {fid}  ({len(pr_boxes)} boxes)",
        )
        bev_gt = render_bev(
            points=pts, bboxes_3d=gt_boxes, scores=None, track_ids=gt_tids,
            xlim=bev_xy_lim, ylim=bev_xy_lim,
            title=f"GT  frame {fid}  ({len(gt_boxes)} boxes)",
        )
        # Same-height stack, side by side.
        if bev_pr.shape != bev_gt.shape:
            h = min(bev_pr.shape[0], bev_gt.shape[0])
            bev_pr = bev_pr[:h]; bev_gt = bev_gt[:h]
        combined = np.hstack([bev_pr, bev_gt])
        cv2.imwrite(str(frames_dir / f"{fid}.jpg"),
                    cv2.cvtColor(combined, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        if n % 50 == 0:
            print(f"  [{n}/{len(frames)}] {fid}")

    if write_video:
        list_file = frames_dir / "_inputs.txt"
        jpg_files = sorted(frames_dir.glob("*.jpg"))
        if not jpg_files:
            print(f"[render_eval_video] {model_name}: no frames rendered, skip video")
            return {"frames_dir": str(frames_dir), "video": None}
        with open(list_file, "w") as f:
            for fr in jpg_files:
                f.write(f"file '{fr.name}'\n")
                f.write(f"duration {1.0/fps:.6f}\n")
            f.write(f"file '{jpg_files[-1].name}'\n")
        cmd = [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", str(list_file),
            "-vsync", "vfr", "-pix_fmt", "yuv420p",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            str(video_path),
        ]
        print(f"[render_eval_video] ffmpeg: {video_path}")
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        list_file.unlink(missing_ok=True)
    return {"frames_dir": str(frames_dir), "video": str(video_path) if write_video else None}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="lidar_gt.evaluate.render_eval_video")
    p.add_argument("--gt-root", required=True)
    p.add_argument("--pred-path", required=True)
    p.add_argument("--pred-format", required=True,
                   choices=("ms3d_pkl", "per_frame_json", "openpcdet_pkl"))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model-name", default="model")
    p.add_argument("--frame-list", default=None,
                   help="optional: text file with one frame_id per line")
    p.add_argument("--class-name", default="Car")
    p.add_argument("--bev-lim", type=float, default=80.0)
    p.add_argument("--fps", type=int, default=5)
    p.add_argument("--min-pred-score", type=float, default=0.3)
    p.add_argument("--yaw-offset-rad", type=float, default=0.0,
                   help="Optional model-specific yaw shift applied at pred load "
                        "(e.g. -1.5707963 for pp-waymo on Boreas).")
    p.add_argument("--no-video", action="store_true",
                   help="render frames only, skip ffmpeg")
    args = p.parse_args(argv)

    fids = None
    if args.frame_list:
        fids = [ln.strip() for ln in Path(args.frame_list).read_text().splitlines()
                if ln.strip()]

    out = render_eval_video(
        gt_root=args.gt_root,
        pred_path=args.pred_path,
        pred_format=args.pred_format,
        out_dir=args.out_dir,
        model_name=args.model_name,
        frame_id_list=fids,
        class_name=args.class_name,
        bev_xy_lim=(-args.bev_lim, args.bev_lim),
        fps=args.fps,
        min_pred_score=args.min_pred_score,
        yaw_offset_rad=args.yaw_offset_rad,
        write_video=not args.no_video,
    )
    print(f"\n{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
