"""lidar_gt CLI — drive the FT MS3D Ensemble pipeline from one experiment YAML.

The three stages of a full labelling run, in order:

    python -m lidar_gt.cli ms3d     --config .../zfull/zfull_ms3d.yaml   # build+detect+fuse
    python -m lidar_gt.cli mctrack  --config .../zfull/zfull_ms3d.yaml   # -> mctrack pkl + CSVs
    python -m lidar_gt.cli ct_track --config .../zfull/zfull_ms3d.yaml   # -> ct_track csv, labels, mp4
    python -m lidar_gt.cli transfer --config .../zfull/zfull_ms3d.yaml   # -> radar-frame csv + labels_radar/

``csv`` re-dumps the CSVs from an existing mctrack pkl without re-tracking.
``ct_video`` renders the FULL-route lidar-frame video (every frame, ``_full``
suffix) from an existing CT_TRACK csv, without re-running ct_track.

plus the individual stages (``build``/``detect``/``fuse``/``render``/``evaluate``)
for re-tuning without redoing the expensive detection sweep.

A config with a ``sequences:`` list runs every sequence in turn; ``--sequence <name>``
restricts it to one. Sequences are independent — one failing does not stop the rest,
and the failures are listed at the end. Every stage skips work whose output already
exists (per detection view, so an interrupted sweep resumes); ``--force`` redoes it.

The YAML is the experiment; there are no per-run scratch scripts.
"""
from __future__ import annotations
import argparse
import json
import traceback
from pathlib import Path

from . import pipeline
from .util.config import PipelineCfg


def _mctrack_video(c):
    o = Path(c.render.out)
    return str(o.with_name(o.stem + "_mctrack" + o.suffix))


_CMDS = {
    "ms3d": lambda c, force: pipeline.stage_ms3d(c, force=force),
    "build": lambda c, force: pipeline.stage_build(c, force=force),
    "detect": lambda c, force: pipeline.stage_detect(c, force=force),
    "fuse": lambda c, force: pipeline.stage_fuse(c, force=force),
    "mctrack": lambda c, force: print(json.dumps(pipeline.stage_mctrack(c), indent=2)),
    "csv": lambda c, force: print(json.dumps(pipeline.stage_csv(c), indent=2)),
    "ct_track": lambda c, force: print(json.dumps(pipeline.stage_export(c), indent=2)),
    "ct_video": lambda c, force: print(json.dumps(pipeline.stage_video_full(c, force=force), indent=2)),
    "transfer": lambda c, force: print(json.dumps(pipeline.stage_transfer(c, force=force), indent=2)),
    "run": lambda c, force: pipeline.run(c),
    "render": lambda c, force: pipeline.stage_render(c),
    "render_mctrack": lambda c, force: pipeline.stage_render(
        c, fname="final_ps_dict_mctrack.pkl", out=_mctrack_video(c)),
    "fuse_render": lambda c, force: (pipeline.stage_fuse(c, force=force), pipeline.stage_render(c)),
    "evaluate": lambda c, force: print(json.dumps(pipeline.evaluate(c), indent=2)),
}


def main():
    ap = argparse.ArgumentParser(prog="lidar_gt")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in _CMDS:
        p = sub.add_parser(c)
        p.add_argument("--config", required=True)
        p.add_argument("--sequence", default=None, help="run only this sequence of a multi-sequence config")
        p.add_argument("--force", action="store_true", help="redo stages whose output already exists")
    args = ap.parse_args()

    cfgs = PipelineCfg.all_from_yaml(args.config, [args.sequence] if args.sequence else None)
    failed = []
    for i, cfg in enumerate(cfgs, 1):
        if len(cfgs) > 1:
            print(f"\n===== [{i}/{len(cfgs)}] {args.cmd}: {cfg.data.sequence} =====", flush=True)
        try:
            _CMDS[args.cmd](cfg, args.force)
        except Exception:
            if len(cfgs) == 1:
                raise
            traceback.print_exc()
            failed.append(cfg.data.sequence)
    if len(cfgs) > 1:
        print(f"\n===== {args.cmd}: {len(cfgs) - len(failed)}/{len(cfgs)} sequences ok =====", flush=True)
        if failed:
            print("failed: " + ", ".join(failed), flush=True)
            raise SystemExit(1)


if __name__ == "__main__":
    main()
