"""Run the eval against every model in models_registry.yaml that has a
pred_path set. Produce a single comparison report (markdown + JSON).

Usage:
    python -m lidar_gt.evaluate.run_all \\
        --gt-root /raid/exi/boreas-objects-v1 \\
        --registry src/lidar_gt/evaluate/models_registry.yaml \\
        --out-dir /raid/exi/eval/reports/
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from pathlib import Path
from typing import Any, List, Tuple

import yaml

from . import runner, report


def _load_registry(path: Path) -> List[dict]:
    with open(path) as f:
        doc = yaml.safe_load(f)
    return doc.get("models", []) or []


# Columns produced by the wide table.
# Each row = (col_header, extractor(result_row) -> Any, fmt_kind)
# fmt_kind in {'str', 'int', 'float3', 'float1', 'pct1'}
def _wide_columns() -> List[Tuple[str, str]]:
    """List of (column_id, display_name) the wide table emits."""
    return [
        ("model",      "model"),
        ("video",      "video"),
        ("group",      "group"),
        ("tracker",    "tracker"),
        ("ap_iou_25",  "AP@0.25"),
        ("ap_iou_50",  "AP@0.50"),
        ("ap_iou_70",  "AP@0.70"),
        ("ap_dist",    "mAP_dist"),
        ("ap_0_30",    "AP_0-30m"),
        ("ap_30_50",   "AP_30-50m"),
        ("ap_50_75",   "AP_50-75m"),
        ("tp",         "TP"),
        ("fp",         "FP"),
        ("fn",         "FN"),
        ("precision",  "Prec"),
        ("recall",     "Recall"),
        ("mota",       "MOTA"),
        ("motp",       "MOTP"),
        ("idf1",       "IDF1"),
        ("idsw",       "IDsw"),
        ("frag",       "Frag"),
        ("mt",         "MT"),
        ("pt",         "PT"),
        ("ml",         "ML"),
        ("trk_recall", "trk_R@50"),
        ("coverage",   "coverage"),
    ]


def _extract_row(r: dict, cls: str = "Car") -> dict:
    """Flatten one result dict into the wide-row schema. None for any missing."""
    det = r.get("detection", {}).get(cls, {}) or {}
    trk = r.get("tracking", {}).get(cls, {}) or {}
    iou = det.get("iou", {}) or {}
    # Per-range AP is nested inside range_ap_iou[<iou_thr>][<bin_label>].
    # The detection metric reports AP per range bin at each iou threshold;
    # display AP@0.5 in the comparison table.
    rng_at_50 = (det.get("range_ap_iou", {}) or {}).get("0.50", {}) or {}
    raw = det.get("raw_iou_0.5", {}) or {}

    def _ap(thr_key: str):
        d = iou.get(thr_key, {})
        return d.get("ap")

    def _rng_ap(bin_key: str):
        b = rng_at_50.get(bin_key, {})
        return b.get("ap") if isinstance(b, dict) else None

    return {
        "model":      r["model"],
        "video":      r.get("video_path") or "",  # link rendered in HTML cell
        "group":      r.get("group", ""),
        "tracker":    r.get("tracker_applied") or "(native)",
        "ap_iou_25":  _ap("0.25"),
        "ap_iou_50":  _ap("0.50"),
        "ap_iou_70":  _ap("0.70"),
        "ap_dist":    det.get("mAP_dist"),
        "ap_0_30":    _rng_ap("0.0-30.0m"),
        "ap_30_50":   _rng_ap("30.0-50.0m"),
        "ap_50_75":   _rng_ap("50.0-75.0m"),
        "tp":         raw.get("tp"),
        "fp":         raw.get("fp"),
        "fn":         raw.get("fn"),
        "precision":  raw.get("precision"),
        "recall":     raw.get("recall"),
        "mota":       trk.get("MOTA"),
        "motp":       trk.get("MOTP"),
        "idf1":       trk.get("IDF1"),
        "idsw":       trk.get("ID_switches"),
        "frag":       trk.get("Fragmentations"),
        "mt":         trk.get("mostly_tracked"),
        "pt":         trk.get("partially_tracked"),
        "ml":         trk.get("mostly_lost"),
        "trk_recall": trk.get("track_recall_50"),
        "coverage":   r.get("frame_coverage"),
    }


# Per-column number kind for csv/html formatting.
_COL_FMT = {
    "model": "str", "video": "str", "group": "str", "tracker": "str",
    "ap_iou_25": "float3", "ap_iou_50": "float3", "ap_iou_70": "float3",
    "ap_dist": "float3",
    "ap_0_30": "float3", "ap_30_50": "float3", "ap_50_75": "float3",
    "tp": "int", "fp": "int", "fn": "int",
    "precision": "float3", "recall": "float3",
    "mota": "float3", "motp": "float3", "idf1": "float3",
    "idsw": "int", "frag": "int",
    "mt": "int", "pt": "int", "ml": "int",
    "trk_recall": "float3",
    "coverage": "pct1",
}

# Columns where higher is better (for HTML colour shading).
_HIGHER_BETTER = {
    "ap_iou_25", "ap_iou_50", "ap_iou_70", "ap_dist",
    "ap_0_30", "ap_30_50", "ap_50_75",
    "tp", "precision", "recall",
    "mota", "motp", "idf1", "trk_recall", "mt", "coverage",
}
_LOWER_BETTER = {"fp", "fn", "idsw", "frag", "ml"}

# Tooltips shown on hover over each column header.
_COL_TOOLTIPS = {
    "model": "Model name from the registry. mmdet3d singles = standalone detectors; "
             "ms3d-* = MS3D++ ensemble variants; *+detzero = adds DetZero refiner.",
    "video": "Click ▶ to open this model's pred-vs-GT BEV comparison video "
             "(left panel: model predictions; right panel: ground truth) in a "
             "new tab. Empty if no video was rendered.",
    "group": "Registry group. Lets you sort similar models together.",
    "tracker": "(native) = the model emits its own track IDs (MS3D's SimpleTrack, "
               "DetZero's tracker, etc.). simpletrack = we applied a post-hoc "
               "SimpleTrack-style tracker for models that don't have one.",
    "ap_iou_25": "Average Precision @ BEV-IoU=0.25. Area under the precision-recall curve, "
                 "matches require ≥25% box overlap. Forgiving threshold — high here means "
                 "boxes are roughly in the right place. Range [0,1], higher better.",
    "ap_iou_50": "Average Precision @ BEV-IoU=0.50. The standard 'is this the right car' "
                 "threshold. KITTI/Waymo convention. AUC over the FULL P-R curve including "
                 "low-score preds (that's why FP counts can look high — see FP tooltip). "
                 "Higher better.",
    "ap_iou_70": "Average Precision @ BEV-IoU=0.70. Strict — requires 70% box overlap. "
                 "Tests box-regression quality. Waymo Vehicle L2 strict threshold.",
    "ap_dist": "mean AP over center-distance thresholds {0.5, 1, 2, 4} m. nuScenes "
               "convention. More forgiving at long range where IoU collapses on small boxes.",
    "ap_0_30":  "AP@IoU=0.5 restricted to GT boxes within 0–30 m of ego.",
    "ap_30_50": "AP@IoU=0.5 restricted to GT boxes 30–50 m from ego.",
    "ap_50_75": "AP@IoU=0.5 restricted to GT boxes 50–75 m from ego. Hardest range.",
    "tp": "True Positives @ IoU=0.5: predictions that match a GT box. Counted using ALL "
          "preds (no score floor) since this row feeds the AP curve.",
    "fp": "False Positives @ IoU=0.5 with ALL predictions kept (score≥0.05). Looks "
          "high because AP wants the full P-R curve, including low-confidence noise. "
          "Tune-time operating point (score≥0.5) would give a much smaller FP.",
    "fn": "False Negatives @ IoU=0.5: GT boxes with no matching prediction. Missed objects.",
    "precision": "TP / (TP+FP) at IoU=0.5 with the score-floor unset. Pessimistic — "
                 "see FP tooltip. Use AP@0.5 for an honest summary.",
    "recall": "TP / (TP+FN) at IoU=0.5 with the score-floor unset. Recall is the more "
              "robust number here since FN doesn't depend on score-floor.",
    "mota": "Multi-Object Tracking Accuracy = 1 - (FN+FP+IDsw)/total_GT. Range (-∞, 1]; "
            "negative when errors exceed total GT. Single operating point: tracking eval "
            "filters predictions by score≥0.3 (configurable). Higher better.",
    "motp": "Average IoU on matched pairs (box-fit quality when match succeeds). "
            "Higher = tighter boxes.",
    "idf1": "F1-score on identity assignments across the sequence. Penalizes ID switches "
            "directly. Best single metric for 'are tracks stable across time?'. Higher better.",
    "idsw": "Number of times a GT object's predicted ID changed. Directly measures the "
            "'flicker' problem — same physical car getting a new ID. Lower better.",
    "frag": "Fragmentation count: number of times a tracked GT got temporarily lost. "
            "Lower better.",
    "mt": "Mostly Tracked: # GT tracks where ≥80% of their frames had a matched "
          "prediction. Higher better.",
    "pt": "Partially Tracked: # GT tracks matched 20–80% of their lifetime.",
    "ml": "Mostly Lost: # GT tracks matched on <20% of their lifetime. Lower better.",
    "trk_recall": "Track-level recall at 50% lifetime: fraction of GT tracks where ≥50% "
                  "of their lifetime had a predicted match. Complements box-level recall.",
    "coverage": "Fraction of labelled GT frames that have predictions for this model. "
                "<100% means scoring is restricted to the available predictions; the "
                "AP/MOTA numbers ARE over only the covered frames, not the full split.",
}


def _fmt_cell(v: Any, kind: str) -> str:
    if v is None:
        return ""
    if kind == "str":
        return str(v)
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if fv != fv:
        return ""
    if kind == "int":
        return str(int(fv))
    if kind == "float3":
        return f"{fv:.3f}"
    if kind == "float1":
        return f"{fv:.1f}"
    if kind == "pct1":
        return f"{100*fv:.1f}%"
    return str(v)


def _write_results_csv(results: List[dict], path: Path) -> None:
    cols = _wide_columns()
    rows = [_extract_row(r) for r in results]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([display for _, display in cols])
        for row in rows:
            w.writerow([_fmt_cell(row[c], _COL_FMT[c]) for c, _ in cols])


def _color_for(value: float, lo: float, hi: float, higher_better: bool) -> str:
    """Map a value in [lo, hi] to a soft red→green gradient (or reverse)."""
    if hi <= lo:
        return ""
    t = max(0.0, min(1.0, (value - lo) / (hi - lo)))
    if not higher_better:
        t = 1.0 - t
    # red (low) -> yellow -> green (high), faint
    r = int(255 - 80 * t)
    g = int(175 + 80 * t) if t > 0.5 else int(255)
    b = int(175)
    g = max(0, min(255, g))
    return f"#{r:02x}{g:02x}{b:02x}"


def _write_results_html(results: List[dict], path: Path, *, title: str) -> None:
    cols = _wide_columns()
    rows = [_extract_row(r) for r in results]

    # Pre-compute per-column min/max for colour shading.
    numeric_cols = {c for c, _ in cols if _COL_FMT[c] not in ("str",)}
    minmax = {}
    for c in numeric_cols:
        vals = [row[c] for row in rows if isinstance(row[c], (int, float))
                and row[c] is not None and row[c] == row[c]]
        if vals:
            minmax[c] = (min(vals), max(vals))

    head_html = "".join(
        f'<th data-col="{c}" onclick="sortBy(\'{c}\')" '
        f'title="{html.escape(_COL_TOOLTIPS.get(c, ""))}">{html.escape(d)}</th>'
        for c, d in cols
    )
    body_rows = []
    for row in rows:
        cells = []
        for c, _ in cols:
            kind = _COL_FMT[c]
            txt = _fmt_cell(row[c], kind)
            bg = ""
            if (c in _HIGHER_BETTER or c in _LOWER_BETTER) and c in minmax:
                lo, hi = minmax[c]
                if isinstance(row[c], (int, float)) and row[c] == row[c]:
                    bg = _color_for(float(row[c]), lo, hi,
                                    higher_better=(c in _HIGHER_BETTER))
            style = f' style="background:{bg}"' if bg else ""
            sort_val = row[c] if row[c] is not None else (
                -1e18 if c in _HIGHER_BETTER else 1e18
            )
            if c == "video":
                # Render as a ▶ link to the local video file (opens in new tab).
                if txt:
                    cell_html = (f'<a href="{html.escape(txt)}" target="_blank" '
                                 f'title="open {html.escape(Path(txt).name)}" '
                                 f'style="text-decoration:none;font-size:1.2em">▶</a>')
                else:
                    cell_html = '<span style="color:#bbb">—</span>'
                cells.append(f'<td data-val="0"{style}>{cell_html}</td>')
            else:
                cells.append(
                    f'<td data-val="{sort_val}"{style}>{html.escape(txt)}</td>'
                )
        body_rows.append("<tr>" + "".join(cells) + "</tr>")
    body_html = "\n".join(body_rows)

    page = f"""<!doctype html>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: -apple-system, system-ui, sans-serif; margin: 1.5em; }}
  h1 {{ font-size: 1.4em; margin-bottom: 0.5em; }}
  .meta {{ color: #666; margin-bottom: 1em; font-size: 0.9em; }}
  table {{ border-collapse: collapse; font-size: 0.85em; }}
  th, td {{ padding: 4px 8px; border: 1px solid #ddd; text-align: right; white-space: nowrap; }}
  th {{ background: #f0f0f0; cursor: help; user-select: none; position: sticky; top: 0; }}
  th[title] {{ text-decoration: underline dotted #999; }}
  th:hover {{ background: #e6e6e6; }}
  th[data-col="model"], td:first-child {{ text-align: left; font-family: monospace; }}
  th[data-col="group"], th[data-col="tracker"], td:nth-child(2), td:nth-child(3) {{ text-align: left; }}
  tr:hover td {{ outline: 1px solid #888; }}
  .legend {{ margin-top: 1em; font-size: 0.8em; color: #666; }}
  .legend span {{ padding: 2px 6px; margin-right: 4px; }}
</style>
<h1>{html.escape(title)}</h1>
<p class="meta">click column header to sort · hover column header for metric explanation · {len(rows)} model(s) · cells colour-coded
  per column (green = best, red = worst within column).</p>
<table id="t">
  <thead><tr>{head_html}</tr></thead>
  <tbody>{body_html}</tbody>
</table>
<p class="legend">
  Detection: <span style="background:#cfd5b3">AP=Average Precision (BEV-IoU)</span>
  Tracking: <span style="background:#cfd5b3">MOTA/IDF1 higher = better; IDsw/Frag/ML lower = better</span>
</p>
<script>
let lastSort = {{col: null, asc: false}};
function sortBy(colId) {{
  const t = document.getElementById('t');
  const tbody = t.tBodies[0];
  const headers = Array.from(t.tHead.rows[0].cells);
  const colIdx = headers.findIndex(h => h.dataset.col === colId);
  const asc = (lastSort.col === colId) ? !lastSort.asc : false;
  lastSort = {{col: colId, asc}};
  const rows = Array.from(tbody.rows);
  rows.sort((a, b) => {{
    const va = parseFloat(a.cells[colIdx].dataset.val);
    const vb = parseFloat(b.cells[colIdx].dataset.val);
    if (isNaN(va) && isNaN(vb)) return a.cells[colIdx].textContent.localeCompare(b.cells[colIdx].textContent);
    if (isNaN(va)) return 1; if (isNaN(vb)) return -1;
    return asc ? va - vb : vb - va;
  }});
  rows.forEach(r => tbody.appendChild(r));
}}
</script>
"""
    path.write_text(page)


def _render_comparison(results: List[dict]) -> str:
    """One-page side-by-side comparison of all evaluated models."""
    from io import StringIO
    out = StringIO()
    w = out.write
    w("# Comparison table\n\n")

    headers = [
        "model", "group",
        "AP@0.25", "AP@0.50", "AP@0.70",
        "mAP_dist",
        "TP", "FP", "FN", "Prec", "Recall",
        "MOTA", "IDF1", "IDsw", "Frag",
        "coverage",
    ]
    w("| " + " | ".join(headers) + " |\n")
    w("|" + "---|" * len(headers) + "\n")
    for r in results:
        cls = "Car"
        det = r["detection"].get(cls, {})
        trk = r["tracking"].get(cls, {})
        iou = det.get("iou", {})
        raw = det.get("raw_iou_0.5", {})

        def num(v, places=3):
            if v is None:
                return "—"
            try:
                fv = float(v)
                if fv != fv:
                    return "n/a"
                return f"{fv:.{places}f}"
            except (TypeError, ValueError):
                return str(v)

        cells = [
            r["model"],
            r.get("group", ""),
            num(iou.get("0.25", {}).get("ap")),
            num(iou.get("0.50", {}).get("ap")),
            num(iou.get("0.70", {}).get("ap")),
            num(det.get("mAP_dist")),
            str(raw.get("tp", "—")),
            str(raw.get("fp", "—")),
            str(raw.get("fn", "—")),
            num(raw.get("precision")),
            num(raw.get("recall")),
            num(trk.get("MOTA")),
            num(trk.get("IDF1")),
            str(trk.get("ID_switches", "—")),
            str(trk.get("Fragmentations", "—")),
            num(100 * r.get("frame_coverage", 0), 1) + "%",
        ]
        w("| " + " | ".join(cells) + " |\n")
    return out.getvalue()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="lidar_gt.evaluate.run_all")
    p.add_argument("--gt-root", required=True)
    p.add_argument("--registry", required=True,
                   help="Path to models_registry.yaml")
    p.add_argument("--out-dir", required=True,
                   help="Directory to write per-model JSON + comparison.md")
    p.add_argument("--only-group", default=None,
                   help="Restrict to one group (e.g. 'ms3d-ensemble').")
    p.add_argument("--only-name", default=None,
                   help="Restrict to one model name.")
    p.add_argument("--name-list", default=None,
                   help="Comma-separated whitelist of model names to score.")
    p.add_argument("--classes", default="Car")
    p.add_argument("--no-tracking", action="store_true")
    p.add_argument("--apply-tracker", choices=("simpletrack",), default=None,
                   help="Apply this post-hoc tracker to every model that "
                        "doesn't have its own. Makes tracking metrics "
                        "comparable across all rows.")
    p.add_argument("--retrack-existing", action="store_true",
                   help="With --apply-tracker, retrack even models that "
                        "already have track_ids (forces apples-to-apples).")
    args = p.parse_args(argv)

    registry = _load_registry(Path(args.registry))
    if args.only_group:
        registry = [m for m in registry if m.get("group") == args.only_group]
    if args.only_name:
        registry = [m for m in registry if m.get("name") == args.only_name]
    if args.name_list:
        wl = {n.strip() for n in args.name_list.split(",") if n.strip()}
        registry = [m for m in registry if m.get("name") in wl]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    classes = tuple(c.strip() for c in args.classes.split(",") if c.strip())
    for m in registry:
        name = m["name"]
        pred_path = m.get("pred_path") or ""
        if not pred_path:
            print(f"[run_all] {name}: pred_path empty -> SKIP (predictions not yet generated)",
                  file=sys.stderr)
            continue
        if not Path(pred_path).exists():
            print(f"[run_all] {name}: pred_path does not exist ({pred_path}) -> SKIP",
                  file=sys.stderr)
            continue
        pred_kwargs = {}
        if m["pred_format"] in ("ms3d_pkl", "openpcdet_pkl"):
            pred_kwargs["shift_z"] = float(m.get("shift_z", 2.0))
        elif m["pred_format"] == "per_frame_json":
            if "yaw_offset_rad" in m:
                pred_kwargs["yaw_offset_rad"] = float(m["yaw_offset_rad"])
        # Optional per-entry threshold overrides (used for @thr=X variants).
        runner_kwargs = {}
        if "min_pred_score" in m:
            runner_kwargs["min_pred_score"] = float(m["min_pred_score"])
        if "tracking_min_pred_score" in m:
            runner_kwargs["tracking_min_pred_score"] = float(m["tracking_min_pred_score"])
        print(f"[run_all] scoring {name}", file=sys.stderr)
        r = runner.evaluate_run(
            gt_root=args.gt_root,
            pred_format=m["pred_format"],
            pred_path=pred_path,
            pred_kwargs=pred_kwargs,
            classes=classes,
            do_tracking=not args.no_tracking,
            apply_tracker=args.apply_tracker,
            apply_tracker_kwargs=(
                {"override_existing": args.retrack_existing}
                if args.apply_tracker else None
            ),
            model_name=name,
            **runner_kwargs,
        )
        r["group"] = m.get("group", "")

        # Resolve video_path: registry entry can specify it explicitly, else
        # discover by convention at /raid/exi/eval/boreas_objects_v1/videos/*/<name>/<name>_vs_gt.mp4.
        # Stored as a path string relative to the HTML output dir if possible.
        vp = m.get("video_path")
        if not vp:
            video_root = Path("/raid/exi/eval/boreas_objects_v1/videos")
            for candidate in video_root.glob(f"*/{name}/{name}*_vs_gt.mp4"):
                vp = str(candidate)
                break
        if vp:
            vp_abs = Path(vp).resolve()
            if vp_abs.is_file():
                try:
                    # Relative path from the report dir (out_dir) to the video,
                    # so the link works when the user opens results.html locally.
                    r["video_path"] = str(vp_abs.relative_to(out_dir.resolve(),
                                                              walk_up=True))
                except (ValueError, TypeError):
                    # Python < 3.12 doesn't support walk_up; fall back to absolute.
                    try:
                        from os.path import relpath
                        r["video_path"] = relpath(str(vp_abs), str(out_dir.resolve()))
                    except Exception:
                        r["video_path"] = str(vp_abs)

        results.append(r)

        (out_dir / f"{name}.json").write_text(
            json.dumps(r, indent=2, default=_json_default))
        (out_dir / f"{name}.md").write_text(report.render_markdown(r))

    cmp_md = _render_comparison(results)
    (out_dir / "comparison.md").write_text(cmp_md)

    csv_path = out_dir / "results.csv"
    html_path = out_dir / "results.html"
    _write_results_csv(results, csv_path)
    _write_results_html(
        results, html_path,
        title=f"Boreas-objects-v1 evaluation — {len(results)} model(s)",
    )

    print(f"[run_all] wrote {len(results)} per-model reports + comparison.md "
          f"+ results.csv + results.html to {out_dir}", file=sys.stderr)
    print(cmp_md)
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
