"""Master CLI: run detection + viz on a Boreas sequence with a configurable model.

Examples:
    # list models
    python scripts/boreas_run.py --list-models

    # short smoke test (50 frames) on default model
    python scripts/boreas_run.py \\
        --seq /raid/exi/boreas-2024-12-04-11-45 \\
        --model centerpoint_nus \\
        --stage all --max-frames 50

    # full sequence
    python scripts/boreas_run.py \\
        --seq /raid/exi/boreas-2024-12-04-11-45 \\
        --model pointpillars_waymo_d5_car \\
        --stage all
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Boreas LiDAR detection pipeline.")
    p.add_argument("--seq", type=str, help="Boreas sequence root (e.g. /raid/exi/boreas-...)")
    p.add_argument("--out", type=str, default=None,
                   help="Output root. Defaults to <seq>/eric_viz_out/")
    p.add_argument("--model", type=str, default="centerpoint_nus",
                   help="Model name from registry (--list-models to see all).")
    p.add_argument("--stage", choices=["detect", "render", "video", "all"], default="all")
    p.add_argument("--score-thr", type=float, default=0.3)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--max-frames", type=int, default=None,
                   help="Limit frames for quick tests.")
    p.add_argument("--frame-list", type=str, default=None,
                   help="Path to a text file with one lidar frame_id (timestamp µs) "
                        "per line; only those frames will be processed. Overrides "
                        "--max-frames when set.")
    p.add_argument("--no-class-score-thr", action="store_true",
                   help="Disable the per-class score floor (registry.score_thr_per_class). "
                        "Use for honest AP evaluation — the per-class floor was tuned "
                        "for visualization, not benchmark scoring.")
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--bev-lim", type=float, default=80.0,
                   help="BEV plot ±range in metres.")
    p.add_argument("--mmdet3d-root", type=str, default=None,
                   help="Path to mmdetection3d/. Defaults to ../mmdetection3d relative to repo.")
    p.add_argument("--weights-dir", type=str, default=None,
                   help="Local weights cache dir. Defaults to <repo>/weights/")
    p.add_argument("--list-models", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    if args.list_models:
        from lidar_gt.detectors.registry import list_models
        print(list_models())
        return 0

    if not args.seq:
        print("error: --seq is required (or pass --list-models)", file=sys.stderr)
        return 2

    seq_root = Path(args.seq).resolve()
    if not seq_root.is_dir():
        print(f"error: --seq path not found: {seq_root}", file=sys.stderr)
        return 2

    out_root = Path(args.out).resolve() if args.out else seq_root / "eric_viz_out"

    # Default mmdet3d_root: assume repo layout <repo>/mmdetection3d/ alongside <repo>/src/
    repo_root = Path(__file__).resolve().parent.parent.parent  # .../LIDAR_Groundtruth
    mmdet3d_root = Path(args.mmdet3d_root).resolve() if args.mmdet3d_root \
        else repo_root / "mmdetection3d"
    weights_dir = Path(args.weights_dir).resolve() if args.weights_dir \
        else repo_root / "weights"

    if args.stage in ("detect", "all") and not mmdet3d_root.is_dir():
        print(f"error: mmdetection3d not found at {mmdet3d_root}", file=sys.stderr)
        return 2

    frame_list = None
    if args.frame_list:
        flpath = Path(args.frame_list).resolve()
        if not flpath.is_file():
            print(f"error: --frame-list file not found: {flpath}", file=sys.stderr)
            return 2
        frame_list = {ln.strip() for ln in flpath.read_text().splitlines()
                      if ln.strip()}
        print(f"[boreas_run] frame-list: restricting to {len(frame_list)} frames",
              file=sys.stderr)

    from lidar_gt.pipeline.run import run_pipeline
    run_pipeline(
        seq_root=seq_root,
        out_root=out_root,
        model_name=args.model,
        mmdet3d_root=mmdet3d_root,
        weights_dir=weights_dir,
        stage=args.stage,
        score_thr=args.score_thr,
        device=args.device,
        max_frames=args.max_frames,
        fps=args.fps,
        bev_lim=args.bev_lim,
        frame_id_whitelist=frame_list,
        apply_per_class_score_thr=not args.no_class_score_thr,
    )
    print(f"\ndone. outputs at: {out_root / args.model}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
