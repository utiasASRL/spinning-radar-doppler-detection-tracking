"""lidar_gt CLI — drive the FT MS3D Ensemble pipeline from one experiment YAML.

    python -m lidar_gt.cli run      --config LIDAR_Groundtruth/configs/ensemble_b.yaml   # full pipeline
    python -m lidar_gt.cli build    --config LIDAR_Groundtruth/configs/ensemble_b.yaml   # stage 1 only
    python -m lidar_gt.cli detect   --config LIDAR_Groundtruth/configs/ensemble_b.yaml   # stage 2 only
    python -m lidar_gt.cli fuse     --config LIDAR_Groundtruth/configs/ensemble_b.yaml   # stage 3 only (re-tune)
    python -m lidar_gt.cli render   --config LIDAR_Groundtruth/configs/ensemble_b.yaml   # stage 4 only
    python -m lidar_gt.cli fuse_render --config LIDAR_Groundtruth/configs/ensemble_b.yaml  # stages 3+4 (re-tune loop)
    python -m lidar_gt.cli evaluate --config LIDAR_Groundtruth/configs/ensemble_b.yaml   # score vs GT

The YAML is the experiment; there are no per-run scratch scripts.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from . import pipeline
from .util.config import PipelineCfg

def _mctrack_video(c):
    o = Path(c.render.out)
    return str(o.with_name(o.stem + "_mctrack" + o.suffix))


_CMDS = {
    "run": lambda c: pipeline.run(c),
    "build": pipeline.stage_build,
    "detect": pipeline.stage_detect,
    "fuse": pipeline.stage_fuse,
    "render": pipeline.stage_render,
    "fuse_render": lambda c: (pipeline.stage_fuse(c), pipeline.stage_render(c)),
    "mctrack": lambda c: print(pipeline.stage_mctrack(c)),
    "render_mctrack": lambda c: pipeline.stage_render(
        c, fname="final_ps_dict_mctrack.pkl", out=_mctrack_video(c)),
    "evaluate": lambda c: print(json.dumps(pipeline.evaluate(c), indent=2)),
}


def main():
    ap = argparse.ArgumentParser(prog="lidar_gt")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in _CMDS:
        sub.add_parser(c).add_argument("--config", required=True)
    args = ap.parse_args()
    _CMDS[args.cmd](PipelineCfg.from_yaml(args.config))


if __name__ == "__main__":
    main()
