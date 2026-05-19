"""Watch the per-phase results dirs and rebuild the combined report when
any of them changes. Use this when fusions/scoring are running in the
background and you want the combined HTML to stay current.

CLI:
    python -m lidar_gt.evaluate.watch_results \\
        [--root /raid/exi/eval/boreas_objects_v1/results] \\
        [--interval 60]

Polls every `interval` seconds. Re-runs `combine_results` only when at
least one source CSV's mtime has changed since the last build.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict


def _csv_mtimes(root: Path) -> Dict[str, float]:
    out = {}
    for csv in root.glob("*/results.csv"):
        if csv.parent.name == "combined":
            continue
        out[str(csv)] = csv.stat().st_mtime
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="lidar_gt.evaluate.watch_results")
    p.add_argument("--root", type=Path,
                   default=Path("/raid/exi/eval/boreas_objects_v1/results"))
    p.add_argument("--interval", type=int, default=60)
    p.add_argument("--once", action="store_true",
                   help="Build combined once and exit (no polling).")
    args = p.parse_args(argv)

    last = _csv_mtimes(args.root)
    print(f"[watch] seeded with {len(last)} per-phase CSVs under {args.root}",
          file=sys.stderr)

    def rebuild(reason: str) -> None:
        print(f"[watch] {reason} -> rebuilding combined", file=sys.stderr)
        rc = subprocess.run(
            [sys.executable, "-m", "lidar_gt.evaluate.combine_results",
             "--root", str(args.root)]
        ).returncode
        print(f"[watch] combine_results rc={rc}", file=sys.stderr)

    rebuild("initial")
    if args.once:
        return 0

    while True:
        try:
            time.sleep(args.interval)
        except KeyboardInterrupt:
            print("[watch] stopped by user", file=sys.stderr)
            return 0
        cur = _csv_mtimes(args.root)
        changed = []
        for path, mt in cur.items():
            if path not in last or last[path] != mt:
                changed.append(Path(path).parent.name)
        new_phases = set(cur) - set(last)
        if new_phases:
            for p in new_phases:
                changed.append(f"new:{Path(p).parent.name}")
        if changed:
            rebuild(f"changed: {', '.join(changed)}")
        last = cur


if __name__ == "__main__":
    raise SystemExit(main())
