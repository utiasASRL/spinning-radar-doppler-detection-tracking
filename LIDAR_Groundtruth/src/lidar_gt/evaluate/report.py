"""Render a runner result dict as a markdown summary."""
from __future__ import annotations

from io import StringIO


def _fmt(v, places: int = 3) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        if v != v:  # NaN
            return "n/a"
        return f"{v:.{places}f}"
    return str(v)


def render_markdown(result: dict) -> str:
    out = StringIO()
    w = out.write

    w(f"# Evaluation report — {result['model']}\n\n")
    w(f"- pred_format: `{result['pred_format']}`\n")
    w(f"- pred_path:   `{result['pred_path']}`\n")
    w(f"- gt_root:     `{result['gt_root']}`\n")
    w(f"- GT frames: {result['n_gt_frames']}   |   "
      f"pred frames: {result['n_pred_frames']}   |   "
      f"coverage: {_fmt(100*result['frame_coverage'], 1)}%\n")
    w(f"- classes scored: {', '.join(result['classes'])}\n")
    w(f"- min_pred_score: {_fmt(result['min_pred_score'])}\n")
    if result.get("tracker_applied"):
        w(f"- post-hoc tracker applied: **{result['tracker_applied']}**\n")
    w("\n")

    # Detection
    if result.get("detection"):
        w("## Detection metrics\n\n")
        for cls, r in result["detection"].items():
            w(f"### {cls}  (n_gt={r['n_gt']})\n\n")
            w("**BEV-IoU AP**\n\n")
            w("| IoU thr | AP    | TP   | FP   | FN   |\n")
            w("|--------:|------:|-----:|-----:|-----:|\n")
            for k, v in r["iou"].items():
                w(f"| {k}   | {_fmt(v['ap'])} | {v['n_tp']} | {v['n_fp']} | {v['n_fn']} |\n")
            w(f"\n**mAP (IoU avg): {_fmt(r['mAP_iou'])}**\n\n")

            w("**Centre-distance AP** (nuScenes-style)\n\n")
            w("| dist thr | AP    | TP   | FP   | FN   |\n")
            w("|---------:|------:|-----:|-----:|-----:|\n")
            for k, v in r["dist"].items():
                w(f"| {k}   | {_fmt(v['ap'])} | {v['n_tp']} | {v['n_fp']} | {v['n_fn']} |\n")
            w(f"\n**mAP (dist avg): {_fmt(r['mAP_dist'])}**\n\n")

            w("**AP by range (IoU)**\n\n")
            row1 = "| range \\ IoU |"
            row2 = "|---:|"
            ious = list(r["range_ap_iou"].keys())
            for io in ious:
                row1 += f" {io} |"
                row2 += "------:|"
            w(row1 + "\n")
            w(row2 + "\n")
            ranges = list(next(iter(r["range_ap_iou"].values())).keys())
            for rng in ranges:
                line = f"| {rng} |"
                for io in ious:
                    line += f" {_fmt(r['range_ap_iou'][io][rng]['ap'])} |"
                w(line + "\n")
            w("\n")

            raw = r["raw_iou_0.5"]
            w(f"**Raw @ IoU=0.5**:  TP={raw['tp']}  FP={raw['fp']}  FN={raw['fn']}  "
              f"Precision={_fmt(raw['precision'])}  Recall={_fmt(raw['recall'])}\n\n")

    # Tracking
    if result.get("tracking"):
        w("## Tracking metrics\n\n")
        for cls, r in result["tracking"].items():
            w(f"### {cls}\n\n")
            w("| MOTA | MOTP | IDF1 | ID-switches | Frag | track-recall@0.5 |\n")
            w("|-----:|-----:|-----:|------------:|-----:|-----------------:|\n")
            w(f"| {_fmt(r['MOTA'])} | {_fmt(r['MOTP'])} | {_fmt(r['IDF1'])} | "
              f"{r['ID_switches']} | {r['Fragmentations']} | "
              f"{_fmt(r.get('track_recall_50'))} |\n\n")
            w(f"- num_FP: {r['num_FP']}   num_FN: {r['num_FN']}\n")
            w(f"- mostly_tracked: {r['mostly_tracked']}   "
              f"partially_tracked: {r['partially_tracked']}   "
              f"mostly_lost: {r['mostly_lost']}\n")
            w(f"- per-frame precision/recall: {_fmt(r['precision_perframe'])} / "
              f"{_fmt(r['recall_perframe'])}\n\n")
    elif result.get("tracking_skipped_reason"):
        w("## Tracking metrics — SKIPPED\n\n")
        w(f"_{result['tracking_skipped_reason']}_\n\n")

    w(f"\n_total_seconds: {_fmt(result['total_seconds'], 1)}_\n")
    return out.getvalue()
