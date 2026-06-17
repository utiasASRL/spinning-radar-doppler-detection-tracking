"""Stage 3 — fuse the detection views into final pseudo-label boxes.

Runs MS3D's label-generation chain as a black box:

  ensemble_kbf.py        Kernel-BasedFusion of the 36 views -> initial_pseudo_labels
  generate_tracks.py     SimpleTrack over vehicles (all + static-only) and peds
  temporal_refinement.py track filtering + rolling-KBF + box propagation
                         -> final_ps_dict.pkl  (the FT MS3D Ensemble GT labels)

Everything MS3D needs is generated into the scratch ``runs/`` dir (the ps_config
and dataset config); the only MS3D-side artifacts are its own ``output/`` and the
``final_ps_dict.pkl`` we write to ``fusion.save_dir`` on /raid. The tunable
fusion/tracking/temporal parameters live in the experiment YAML's ``fusion:``
block (MS3D key names, verbatim) — this is the main parameter-tuning surface.
"""
from __future__ import annotations
import pickle
import subprocess
from pathlib import Path

import yaml

from .util.config import PipelineCfg

# MS3D tools, in order. cls_id 1 = Vehicle, 2 = Pedestrian; --static_veh adds the
# static-vehicle track pass. The pedestrian pass is allowed to fail (vehicle-only
# clips); we then write an empty ped track file so temporal_refinement proceeds.
_STAGES = [
    (["ensemble_kbf.py"], True),
    (["generate_tracks.py", "--cls_id", "1"], True),
    (["generate_tracks.py", "--cls_id", "1", "--static_veh"], True),
    (["generate_tracks.py", "--cls_id", "2"], False),
    (["temporal_refinement.py"], True),
]


def write_ps_config(cfg: PipelineCfg, dets_txt: str, data_cfg_path: str, out_dir: str) -> str:
    """Assemble the MS3D ps_config from the YAML fusion block + the 3 run paths."""
    save_dir = str(Path(cfg.fusion["save_dir"]).resolve())
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    body = {k: v for k, v in cfg.fusion.items() if k not in ("save_dir", "shift_coor")}
    # MS3D tools run with cwd=tools, so every path we hand them must be absolute.
    ps = {"DETS_TXT": str(Path(dets_txt).resolve()), "SAVE_DIR": save_dir,
          "DATA_CONFIG_PATH": data_cfg_path, **body}
    out = Path(out_dir) / "ps_config.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.dump(ps, sort_keys=False))
    return str(out.resolve())


def run_fusion(cfg: PipelineCfg, ps_config: str) -> str:
    """Run the MS3D chain. Returns the path to final_ps_dict.pkl."""
    save_dir = Path(cfg.fusion["save_dir"])
    log = open(save_dir / "fusion.log", "w")
    for args, hard in _STAGES:
        print(f"[fuse] {' '.join(args)}", flush=True)
        rc = subprocess.run([cfg.ms3d.python, *args, "--ps_cfg", ps_config],
                            cwd=cfg.ms3d.tools, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            if hard:
                raise RuntimeError(f"MS3D stage {args[0]} failed (rc={rc}); see {save_dir/'fusion.log'}")
            ped = save_dir / "tracks_world_ped.pkl"      # vehicle-only: synthesize empty ped tracks
            if not ped.exists():
                pickle.dump({}, open(ped, "wb"))
    final = save_dir / "final_ps_dict.pkl"
    if not final.exists():
        raise RuntimeError(f"fusion finished but {final} is missing; see {save_dir/'fusion.log'}")
    print(f"[fuse] done -> {final}", flush=True)
    return str(final)
