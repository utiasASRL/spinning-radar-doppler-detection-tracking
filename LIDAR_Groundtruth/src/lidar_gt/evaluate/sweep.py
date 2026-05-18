"""Generic parameter sweeper.

Pipeline-agnostic: any tool that
  (1) reads a YAML config file, and
  (2) writes a single output file (e.g. final_ps_dict.pkl, per-frame JSON dir)

can be swept by writing a small sweep config describing the parameter grid
plus the commands to run. The sweeper:

  1. For every Cartesian combo of the sweep grid:
       - Patches the base YAML config (deep merge via dotted-path keys).
       - Writes a temp config file under <output_dir>/<auto_name>/cfg.yaml.
       - Runs the user-supplied commands with $CFG / $OUT / $WORKDIR placeholders.
       - Copies the resulting output file to <output_dir>/<auto_name>.<ext>.
  2. Emits a registry-fragment yaml at <output_dir>/registry_fragment.yaml that
     can be pasted into models_registry.yaml or fed straight to run_all.

Skip-existing: if the output already exists for a combo, that combo is skipped.
This makes long sweeps resumable without manual bookkeeping.

CLI:
    python -m lidar_gt.evaluate.sweep --config sweep_config.yaml \\
        [--parallel N] [--auto-eval --gt-root /raid/exi/boreas-objects-v1]
"""
from __future__ import annotations

import argparse
import itertools
import shutil
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import yaml


# ---------------------------------------------------------------------------
# YAML helpers
# ---------------------------------------------------------------------------

def _set_by_dotted(d: Dict, path: str, value: Any) -> None:
    """Set d[a][b][c] = value for path 'a.b.c', creating intermediate dicts."""
    keys = path.split(".")
    cur = d
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value


def _get_by_dotted(d: Dict, path: str) -> Any:
    cur = d
    for k in path.split("."):
        cur = cur[k]
    return cur


# ---------------------------------------------------------------------------
# Auto-naming
# ---------------------------------------------------------------------------

_SAFE_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-+"


def _sanitize(s: str) -> str:
    return "".join(c if c in _SAFE_CHARS else "_" for c in s)


def _short_param_name(dotted: str) -> str:
    """Take 'TRACKING.VEH_ALL.RUNNING.MIN_HITS_TO_BIRTH' -> 'min_hits_to_birth'.
    Picks the leaf, lowercases, dashes->underscores. If a user prefers a custom
    short name they can put it directly in the sweep entry's 'alias' field."""
    return dotted.split(".")[-1].lower()


def _combo_name(prefix: str, combo: Sequence[Tuple[str, Any]]) -> str:
    """Build 'prefix__min_hits=5__max_age=12' from list of (alias, value) pairs."""
    parts = [f"{alias}={_sanitize(str(value))}" for alias, value in combo]
    return prefix + ("__" + "__".join(parts) if parts else "")


# ---------------------------------------------------------------------------
# Sweep driver
# ---------------------------------------------------------------------------

def _expand_grid(grid: Sequence[dict]) -> List[List[Tuple[str, str, Any]]]:
    """Expand the grid spec into a list of combos. Each combo is a list of
    (dotted_path, alias, value) tuples — one entry per swept dim."""
    dims = []
    for entry in grid:
        dotted = entry["dim"]
        alias = entry.get("alias") or _short_param_name(dotted)
        values = entry["values"]
        dims.append([(dotted, alias, v) for v in values])
    return [list(c) for c in itertools.product(*dims)]


def _resolve_placeholders(arg: str, *, cfg_path: Path, out_path: Path,
                          workdir: Path) -> str:
    return (
        arg.replace("$CFG", str(cfg_path))
           .replace("$OUT", str(out_path))
           .replace("$WORKDIR", str(workdir))
    )


def _run_one_combo(
    combo: List[Tuple[str, str, Any]],
    base_cfg: dict,
    base_cfg_path: Path,
    output_dir: Path,
    name_prefix: str,
    pipeline: dict,
    output_pkl_in_workdir: str,
    output_ext: str,
    output_dir_field: str | None,
    pre_stage: List[dict],
) -> Tuple[str, Path, dict, dict]:
    """Run one combination. Returns (name, copied_output_path, applied_params, status)."""
    short_combo = [(alias, val) for _, alias, val in combo]
    name = _combo_name(name_prefix, short_combo)
    out_pkl_path = output_dir / f"{name}.{output_ext.lstrip('.')}"

    status: dict = {"name": name, "skipped": False, "error": None,
                    "seconds": 0.0, "cmds_ran": 0}

    if out_pkl_path.exists():
        status["skipped"] = True
        applied = {dotted: val for dotted, _, val in combo}
        return name, out_pkl_path, applied, status

    # Patch the base config.
    cfg = deepcopy(base_cfg)
    applied: Dict[str, Any] = {}
    for dotted, _alias, val in combo:
        _set_by_dotted(cfg, dotted, val)
        applied[dotted] = val

    # Lay out a per-combo workdir. The pipeline will write its outputs HERE,
    # via output_dir_field (a key like "SAVE_DIR" that points at this dir).
    combo_dir = output_dir / "_workdirs" / name
    combo_dir.mkdir(parents=True, exist_ok=True)
    if output_dir_field:
        _set_by_dotted(cfg, output_dir_field, str(combo_dir))

    # Symlink any pre-staged input files (e.g. initial_pseudo_labels.pkl) into
    # the combo workdir so the pipeline finds them without re-running upstream.
    for stage in pre_stage:
        src = Path(stage["source"]).expanduser().resolve()
        dst = combo_dir / stage["target"]
        if not src.is_file():
            raise FileNotFoundError(f"pre_stage source missing: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src)

    combo_cfg_path = combo_dir / "config.yaml"
    with open(combo_cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    workdir = Path(pipeline.get("cwd", ".")).resolve()
    log_path = combo_dir / "pipeline.log"

    t0 = time.time()
    try:
        with open(log_path, "w") as log:
            log.write(f"# combo: {name}\n# applied: {applied}\n\n")
            for cmd_tpl in pipeline["commands"]:
                cmd = [_resolve_placeholders(str(a),
                                             cfg_path=combo_cfg_path,
                                             out_path=combo_dir,
                                             workdir=workdir)
                       for a in cmd_tpl]
                log.write(f"\n$ {' '.join(cmd)}\n")
                log.flush()
                subprocess.run(cmd, cwd=str(workdir), stdout=log,
                               stderr=subprocess.STDOUT, check=True)
                status["cmds_ran"] += 1
        # Resolve where the pipeline's output actually landed.
        # Priority:
        #   1. absolute path in output_pkl
        #   2. <combo_dir>/<output_pkl>    (when output_dir_field is set,
        #                                   pipelines write there)
        #   3. <base_cfg.parent.parent>/<output_pkl>  (legacy convention)
        raw_out_path = Path(output_pkl_in_workdir)
        if raw_out_path.is_absolute():
            pass
        elif (combo_dir / output_pkl_in_workdir).exists():
            raw_out_path = combo_dir / output_pkl_in_workdir
        else:
            raw_out_path = base_cfg_path.parent.parent / output_pkl_in_workdir
        if not raw_out_path.exists():
            raise FileNotFoundError(
                f"pipeline finished but expected output not found: {raw_out_path}"
            )
        out_pkl_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(raw_out_path, out_pkl_path)
    except subprocess.CalledProcessError as e:
        status["error"] = f"subprocess failed (rc={e.returncode}); see {log_path}"
    except Exception as e:
        status["error"] = f"{type(e).__name__}: {e} (see {log_path})"
    status["seconds"] = time.time() - t0
    return name, out_pkl_path, applied, status


# ---------------------------------------------------------------------------
# Registry fragment writer
# ---------------------------------------------------------------------------

def _write_registry_fragment(entries: List[dict], path: Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump({"models": entries}, f, sort_keys=False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _validate_sweep_config(doc: dict) -> None:
    required = ["base_config", "pipeline", "output_dir", "output_pkl",
                "pred_format", "group", "sweep"]
    missing = [k for k in required if k not in doc]
    if missing:
        raise ValueError(f"sweep config missing required keys: {missing}")
    if "commands" not in doc["pipeline"]:
        raise ValueError("pipeline.commands is required")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="lidar_gt.evaluate.sweep")
    p.add_argument("--config", required=True,
                   help="Path to the sweep config yaml.")
    p.add_argument("--parallel", type=int, default=1,
                   help="Max combos to run in parallel (default 1).")
    p.add_argument("--auto-eval", action="store_true",
                   help="After generation, run run_all on the produced "
                        "registry fragment.")
    p.add_argument("--gt-root", default=None,
                   help="Required when --auto-eval is set.")
    p.add_argument("--apply-tracker", choices=("simpletrack",), default=None,
                   help="With --auto-eval: pass through to run_all.")
    p.add_argument("--retrack-existing", action="store_true",
                   help="With --auto-eval --apply-tracker: force-override "
                        "model-native track IDs.")
    args = p.parse_args(argv)

    with open(args.config) as f:
        sw = yaml.safe_load(f)
    _validate_sweep_config(sw)

    base_cfg_path = Path(sw["base_config"]).resolve()
    if not base_cfg_path.is_file():
        print(f"[sweep] base_config not found: {base_cfg_path}", file=sys.stderr)
        return 2
    with open(base_cfg_path) as f:
        base_cfg = yaml.safe_load(f)

    output_dir = Path(sw["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    output_ext = sw.get("output_ext", "pkl")
    name_prefix = sw.get("name_prefix", base_cfg_path.stem)
    output_dir_field = sw.get("output_dir_field")  # e.g. "SAVE_DIR"
    pre_stage = sw.get("pre_stage", []) or []
    combos = _expand_grid(sw["sweep"])
    if not combos:
        print("[sweep] empty grid — nothing to do", file=sys.stderr)
        return 0

    print(f"[sweep] {len(combos)} combinations -> {output_dir}", file=sys.stderr)

    # Run combos. We keep the parallel implementation small: thread pool over
    # subprocess.run (each combo is mostly subprocess time so the GIL doesn't
    # hurt). For safety, default is parallel=1 (sequential).
    results: List[Tuple[str, Path, dict, dict]] = []
    if args.parallel <= 1:
        for combo in combos:
            r = _run_one_combo(
                combo, base_cfg, base_cfg_path, output_dir,
                name_prefix, sw["pipeline"], sw["output_pkl"], output_ext,
                output_dir_field, pre_stage,
            )
            _print_combo_status(r)
            results.append(r)
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=args.parallel) as ex:
            futs = {
                ex.submit(
                    _run_one_combo, combo, base_cfg, base_cfg_path,
                    output_dir, name_prefix, sw["pipeline"],
                    sw["output_pkl"], output_ext,
                    output_dir_field, pre_stage,
                ): combo
                for combo in combos
            }
            for fut in as_completed(futs):
                r = fut.result()
                _print_combo_status(r)
                results.append(r)

    # Build registry fragment.
    entries: List[dict] = []
    for name, out_path, applied, status in results:
        if status["error"]:
            continue
        entry = {
            "name": name,
            "group": sw["group"],
            "pred_format": sw["pred_format"],
            "pred_path": str(out_path),
            "notes": f"sweep: {applied}",
        }
        if sw["pred_format"] == "ms3d_pkl":
            entry["shift_z"] = float(sw.get("shift_z", 2.0))
        entries.append(entry)

    frag_path = output_dir / "registry_fragment.yaml"
    _write_registry_fragment(entries, frag_path)
    print(f"[sweep] wrote registry fragment: {frag_path}", file=sys.stderr)

    failures = [r for r in results if r[3]["error"]]
    if failures:
        print(f"[sweep] {len(failures)} combos failed; see per-combo "
              f"pipeline.log files in {output_dir}/_workdirs/", file=sys.stderr)

    if args.auto_eval:
        if not args.gt_root:
            print("--auto-eval requires --gt-root", file=sys.stderr)
            return 2
        if not entries:
            print("[sweep] no successful combos — skipping auto-eval", file=sys.stderr)
            return 1
        report_dir = output_dir / "eval_reports"
        report_dir.mkdir(exist_ok=True)
        cmd = [
            sys.executable, "-m", "lidar_gt.evaluate.run_all",
            "--gt-root", args.gt_root,
            "--registry", str(frag_path),
            "--out-dir", str(report_dir),
            "--only-group", sw["group"],
        ]
        if args.apply_tracker:
            cmd += ["--apply-tracker", args.apply_tracker]
            if args.retrack_existing:
                cmd += ["--retrack-existing"]
        print(f"[sweep] auto-eval: {' '.join(cmd)}", file=sys.stderr)
        rc = subprocess.run(cmd).returncode
        return rc

    return 0 if not failures else 1


def _print_combo_status(r: Tuple[str, Path, dict, dict]) -> None:
    name, out_path, applied, status = r
    if status["skipped"]:
        print(f"[sweep] {name}  SKIP (already exists)", file=sys.stderr)
    elif status["error"]:
        print(f"[sweep] {name}  FAIL  ({status['seconds']:.1f}s): {status['error']}",
              file=sys.stderr)
    else:
        print(f"[sweep] {name}  ok  ({status['seconds']:.1f}s, "
              f"{status['cmds_ran']} cmds) -> {out_path}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
