"""CLI: `python -m lidar_gt.evaluate ...`"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import runner, report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="lidar_gt.evaluate",
        description=(
            "Score one model's predictions against the boreas-objects-v1 "
            "ground truth. Outputs a markdown summary to stdout and an "
            "optional JSON dump for machine-readable comparison."
        ),
    )
    p.add_argument("--gt-root", required=True,
                   help="Path to boreas-objects-v1 root "
                        "(must contain labels_detection/, labels_tracking/).")
    p.add_argument("--pred-path", required=True,
                   help="Path to the prediction file or directory "
                        "(pkl for ms3d_pkl, dir for per_frame_json).")
    p.add_argument("--pred-format", required=True,
                   choices=("ms3d_pkl", "per_frame_json"))
    p.add_argument("--model-name", default=None,
                   help="Display name for the report. Defaults to the pred basename.")
    p.add_argument("--classes", default="Car",
                   help="Comma-separated class names to score. v1 default: Car.")
    p.add_argument("--iou-thresholds", default="0.25,0.5,0.7")
    p.add_argument("--dist-thresholds", default="0.5,1.0,2.0,4.0")
    p.add_argument("--range-bins", default="0:30,30:50,50:75",
                   help="Range bins, format lo:hi separated by commas.")
    p.add_argument("--min-pred-score", type=float, default=0.0)
    p.add_argument("--tracking-iou", type=float, default=0.5)
    p.add_argument("--no-detection", action="store_true")
    p.add_argument("--no-tracking", action="store_true")
    p.add_argument("--apply-tracker", choices=("simpletrack",), default=None,
                   help="Apply a post-hoc tracker to predictions that don't "
                        "carry track_ids (e.g. raw CenterPoint). Use "
                        "'simpletrack' to assign stable IDs so tracking "
                        "metrics can be computed.")
    p.add_argument("--retrack-existing", action="store_true",
                   help="With --apply-tracker, retrack even if predictions "
                        "already carry track_ids. Use for head-to-head 'same "
                        "tracker on every model' comparisons.")
    p.add_argument("--shift-z", type=float, default=2.0,
                   help="MS3D SHIFT_COOR z to subtract from MS3D pkl boxes "
                        "(default 2.0 for Boreas). Set to 0 if your pkl is "
                        "already in lidar frame.")
    p.add_argument("--out-json", default=None,
                   help="If set, dump the full result dict to this JSON path.")
    p.add_argument("--quiet", action="store_true",
                   help="Suppress markdown stdout (still writes --out-json).")
    args = p.parse_args(argv)

    classes = tuple(c.strip() for c in args.classes.split(",") if c.strip())
    iou_thresholds = tuple(float(x) for x in args.iou_thresholds.split(","))
    dist_thresholds = tuple(float(x) for x in args.dist_thresholds.split(","))
    range_bins = tuple(
        tuple(float(z) for z in b.split(":")) for b in args.range_bins.split(",")
    )

    pred_kwargs = {}
    if args.pred_format == "ms3d_pkl":
        pred_kwargs["shift_z"] = args.shift_z

    model_name = args.model_name or Path(args.pred_path).stem

    result = runner.evaluate_run(
        gt_root=args.gt_root,
        pred_format=args.pred_format,
        pred_path=args.pred_path,
        pred_kwargs=pred_kwargs,
        classes=classes,
        iou_thresholds=iou_thresholds,
        dist_thresholds=dist_thresholds,
        range_bins=range_bins,
        do_detection=not args.no_detection,
        do_tracking=not args.no_tracking,
        tracking_iou_threshold=args.tracking_iou,
        min_pred_score=args.min_pred_score,
        apply_tracker=args.apply_tracker,
        apply_tracker_kwargs={"override_existing": args.retrack_existing} if args.apply_tracker else None,
        model_name=model_name,
    )

    if not args.quiet:
        print(report.render_markdown(result))

    if args.out_json:
        outp = Path(args.out_json)
        outp.parent.mkdir(parents=True, exist_ok=True)
        with open(outp, "w") as f:
            json.dump(result, f, indent=2, default=_json_default)
        print(f"[lidar_gt.evaluate] wrote {outp}", file=sys.stderr)

    return 0


def _json_default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not serializable: {type(o)}")


if __name__ == "__main__":
    raise SystemExit(main())
