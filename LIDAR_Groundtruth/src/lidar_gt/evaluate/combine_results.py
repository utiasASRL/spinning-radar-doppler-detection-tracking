"""Aggregate every phase's results.csv into one combined CSV + sortable HTML.

Reads:
  /raid/exi/eval/boreas_objects_v1/results/{phase}/results.csv
  for phase in {phase1_mmdet3d_singles, phase1_5_ms3d_source_standalone,
                phase2_ms3d_fusions, phase3_detzero_sweeps, ...}

Writes:
  /raid/exi/eval/boreas_objects_v1/results/combined/{results.csv, results.html, last_updated.txt}

Idempotent — safe to re-run as new phase reports land. Honors the same
columns + tooltips + colour shading + video links as run_all's HTML.

CLI:
    python -m lidar_gt.evaluate.combine_results \\
        [--root /raid/exi/eval/boreas_objects_v1/results]

Without args, uses the default boreas-objects-v1 path. New phase folders
are picked up automatically — just drop them under results/ and re-run.
"""
from __future__ import annotations

import argparse
import csv
import html
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from .run_all import (
    _COL_FMT, _COL_TOOLTIPS, _HIGHER_BETTER, _LOWER_BETTER,
    _color_for, _fmt_cell, _wide_columns,
)

DEFAULT_ROOT = Path("/raid/exi/eval/boreas_objects_v1/results")
PHASE_ORDER = [
    "phase1_mmdet3d_singles",
    "phase1_5_ms3d_source_standalone",
    "phase2_ms3d_fusions",
    "phase3_detzero_sweeps",
    "phase3_simpletrack_sweeps",
]


def _load_video_manifest(results_root: Path) -> Dict[str, str]:
    """Optional manifest mapping model_name -> video path (abs or relative to
    results_root). Lets us attach videos to rows whose phase CSV lacks a video
    column (sweep/ablation outputs). Format: CSV with columns model,video."""
    manifest_path = results_root / "video_manifest.csv"
    out: Dict[str, str] = {}
    if not manifest_path.is_file():
        return out
    with open(manifest_path) as f:
        for r in csv.DictReader(f):
            model = (r.get("model") or "").strip()
            vid = (r.get("video") or "").strip()
            if not model or not vid:
                continue
            p = Path(vid)
            if not p.is_absolute():
                p = (results_root / vid).resolve()
            if p.is_file():
                out[model] = str(p)
    return out


def _collect_rows(results_root: Path) -> List[Dict[str, str]]:
    """Walk results_root for every */results.csv and union the rows."""
    rows: List[Dict[str, str]] = []
    seen = set()  # (model_name, phase) — dedupe across re-runs
    manifest = _load_video_manifest(results_root)

    # Stable order: known phases first, then anything else.
    phase_dirs = []
    for known in PHASE_ORDER:
        d = results_root / known
        if d.is_dir() and (d / "results.csv").is_file():
            phase_dirs.append(d)
    for d in sorted(results_root.iterdir()):
        if d.is_dir() and d.name not in PHASE_ORDER and (d / "results.csv").is_file():
            phase_dirs.append(d)

    for phase_dir in phase_dirs:
        phase = phase_dir.name
        if phase == "combined":
            continue
        csv_path = phase_dir / "results.csv"
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for r in reader:
                # Add phase column + remap video path so it's relative to
                # combined/ (which is one level below results/, so we go up
                # two and into the per-phase videos/ ... wait, results.csv
                # in each phase has video already as a path relative to its
                # OWN results.html. To keep it working from combined/, we
                # need to splice "../<phase>/<original_rel_video>" -- but
                # simpler: store absolute path and let the HTML link to it.
                video = r.get("video", "").strip()
                if video and video != "—" and not video.startswith("/"):
                    # Resolve relative to that phase's results.html location.
                    abs_video = (csv_path.parent / video).resolve()
                    if abs_video.is_file():
                        r["video"] = str(abs_video)
                    else:
                        r["video"] = ""
                # Manifest override (attaches videos to rows whose CSV lacks one).
                model_name = r.get("model", "")
                if model_name in manifest:
                    r["video"] = manifest[model_name]
                key = (model_name, phase)
                if key in seen:
                    continue
                seen.add(key)
                # Inject the phase so we can colour/sort by it
                r["_phase"] = phase
                rows.append(r)
    return rows


def _write_combined_csv(rows: List[Dict[str, str]], out_path: Path) -> None:
    if not rows:
        out_path.write_text("")
        return
    cols = _wide_columns()
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        # Add a "phase" column on the left of "model"
        w.writerow(["phase"] + [d for _, d in cols])
        for r in rows:
            row_out = [r.get("_phase", "")]
            for c, _ in cols:
                # CSV column names in the source files use the *display* name
                # (matching _wide_columns); look it up directly.
                display = dict(_wide_columns())[c]
                row_out.append(r.get(display, ""))
            w.writerow(row_out)


def _make_relative(video_abs: str, out_dir: Path) -> str:
    if not video_abs:
        return ""
    try:
        p = Path(video_abs).resolve()
        from os.path import relpath
        return relpath(str(p), str(out_dir.resolve()))
    except Exception:
        return video_abs


def _row_value(r: Dict[str, str], col_id: str):
    """Extract a numeric value (or str) for a column id, parsing the CSV string."""
    display = dict(_wide_columns())[col_id]
    raw = r.get(display, "").strip()
    if raw in ("", "—", "n/a"):
        return None
    if col_id == "coverage":
        # Accept both "9.7%" and raw decimal "0.0965"
        try:
            if raw.endswith("%"):
                return float(raw[:-1]) / 100.0
            v = float(raw)
            # Some writers emit fractions (0.097), others emit percentages (9.7).
            # Heuristic: values <= 1.0 are fractions; > 1.0 are already-percent.
            return v if v <= 1.0 else v / 100.0
        except ValueError:
            return None
    kind = _COL_FMT[col_id]
    if kind == "str":
        return raw
    try:
        return float(raw)
    except ValueError:
        return raw


def _write_combined_html(rows: List[Dict[str, str]], out_path: Path, *, title: str) -> None:
    cols = _wide_columns()
    # Convert CSV-string rows into typed cells for HTML rendering.
    typed_rows = []
    for r in rows:
        typed = {"_phase": r.get("_phase", "")}
        for c, _ in cols:
            typed[c] = _row_value(r, c)
        # Rewrite video path relative to combined output dir.
        typed["video"] = _make_relative(r.get("video", "").strip() or typed["video"] or "",
                                         out_path.parent)
        typed_rows.append(typed)

    numeric_cols = {c for c, _ in cols if _COL_FMT[c] not in ("str",)}
    minmax = {}
    for c in numeric_cols:
        vals = [tr[c] for tr in typed_rows
                if isinstance(tr[c], (int, float)) and tr[c] is not None and tr[c] == tr[c]]
        if vals:
            minmax[c] = (min(vals), max(vals))

    head_cells = ['<th data-col="_phase" onclick="sortBy(\'_phase\')" '
                  'title="Eval phase: phase1=mmdet3d singles, phase1_5=Waymo '
                  'source standalones, phase2=MS3D fusions, phase3=DetZero/sweeps.">phase</th>']
    head_cells += [
        f'<th data-col="{c}" onclick="sortBy(\'{c}\')" '
        f'title="{html.escape(_COL_TOOLTIPS.get(c, ""))}">{html.escape(d)}</th>'
        for c, d in cols
    ]
    head_html = "".join(head_cells)

    body_rows = []
    for tr in typed_rows:
        cells = []
        # phase cell
        phase = tr["_phase"]
        cells.append(f'<td data-val="{html.escape(phase)}" style="font-family:monospace;font-size:0.85em">{html.escape(phase)}</td>')
        for c, _ in cols:
            kind = _COL_FMT[c]
            val = tr[c]
            txt = _fmt_cell(val, kind)
            bg = ""
            if (c in _HIGHER_BETTER or c in _LOWER_BETTER) and c in minmax:
                lo, hi = minmax[c]
                if isinstance(val, (int, float)) and val == val:
                    bg = _color_for(float(val), lo, hi, higher_better=(c in _HIGHER_BETTER))
            style = f' style="background:{bg}"' if bg else ""
            sort_val = val if val is not None else (-1e18 if c in _HIGHER_BETTER else 1e18)
            if c == "video":
                if txt:
                    cell_html = (f'<a href="{html.escape(txt)}" target="_blank" '
                                 f'title="open {html.escape(Path(txt).name)}" '
                                 f'style="text-decoration:none;font-size:1.2em">▶</a>')
                else:
                    cell_html = '<span style="color:#bbb">—</span>'
                cells.append(f'<td data-val="0"{style}>{cell_html}</td>')
            else:
                cells.append(f'<td data-val="{sort_val}"{style}>{html.escape(txt)}</td>')
        body_rows.append("<tr>" + "".join(cells) + "</tr>")
    body_html = "\n".join(body_rows)

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    page = f"""<!doctype html>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: -apple-system, system-ui, sans-serif; margin: 1.5em; }}
  h1 {{ font-size: 1.4em; margin-bottom: 0.3em; }}
  .meta {{ color: #666; margin-bottom: 1em; font-size: 0.9em; }}
  table {{ border-collapse: collapse; font-size: 0.82em; }}
  th, td {{ padding: 4px 8px; border: 1px solid #ddd; text-align: right; white-space: nowrap; }}
  th {{ background: #f0f0f0; cursor: help; user-select: none; position: sticky; top: 0; }}
  th:hover {{ background: #e6e6e6; }}
  th[title] {{ text-decoration: underline dotted #999; }}
  th[data-col="model"], td:nth-child(2) {{ text-align: left; font-family: monospace; }}
  th[data-col="_phase"], th[data-col="group"], th[data-col="tracker"],
    td:first-child, td:nth-child(4), td:nth-child(5) {{ text-align: left; }}
  tr:hover td {{ outline: 1px solid #888; }}
</style>
<h1>{html.escape(title)}</h1>
<p class="meta">Updated {stamp} · {len(typed_rows)} model rows across {len({tr["_phase"] for tr in typed_rows})} phases ·
click column header to sort · hover for metric explanation · cells colour-coded
green=best/red=worst within each column · ▶ opens that row's pred-vs-GT BEV video.</p>
<table id="t">
  <thead><tr>{head_html}</tr></thead>
  <tbody>{body_html}</tbody>
</table>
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
    out_path.write_text(page)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="lidar_gt.evaluate.combine_results")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                   help="Path containing per-phase results subdirs.")
    args = p.parse_args(argv)

    rows = _collect_rows(args.root)
    if not rows:
        print(f"[combine] no per-phase results found under {args.root}", file=sys.stderr)
        return 1

    out_dir = args.root / "combined"
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_combined_csv(rows, out_dir / "results.csv")
    _write_combined_html(rows, out_dir / "results.html",
                        title="Boreas-objects-v1 evaluation — combined")
    (out_dir / "last_updated.txt").write_text(
        datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"  ({len(rows)} models)\n")
    print(f"[combine] {len(rows)} rows -> {out_dir}/results.{{csv,html}}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
