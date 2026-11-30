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
import os
import pickle
import subprocess
from pathlib import Path

import numpy as np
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


def _strip_ego(final_path: str, ego_rect, neg_only: bool) -> None:
    """Drop the ego-car box from final_ps_dict in place. ``ego_rect`` = [x0,x1,y0,y1]
    in the (rotated) detection frame; a box is ego if its centre is inside it. The
    detection-stage ``vehicle_filter`` already removes ego per view; this is the
    belt-and-suspenders pass so temporal-refinement re-synthesis can't leak it into
    the saved labels. ``neg_only`` keeps confident (cls>0) boxes, removing only the
    below-PS_TH ego detections (cls<0)."""
    x0, x1, y0, y1 = ego_rect
    d = pickle.load(open(final_path, "rb"))
    removed = 0
    for e in d.values():
        g = np.asarray(e["gt_boxes"])
        if g.shape[0] == 0:
            continue
        ego = (g[:, 0] >= x0) & (g[:, 0] <= x1) & (g[:, 1] >= y0) & (g[:, 1] <= y1)
        if neg_only:
            ego &= g[:, 7] < 0
        if not ego.any():
            continue
        keep = ~ego
        removed += int(ego.sum())
        for k, v in list(e.items()):
            if isinstance(v, np.ndarray) and v.shape[:1] == ego.shape:
                e[k] = v[keep]
    pickle.dump(d, open(final_path, "wb"))
    print(f"[fuse] stripped {removed} ego boxes from final_ps", flush=True)


def run_fusion(cfg: PipelineCfg, ps_config: str) -> str:
    """Run the MS3D chain. Returns the path to final_ps_dict.pkl."""
    save_dir = Path(cfg.fusion["save_dir"])
    log = open(save_dir / "fusion.log", "w")
    for args, hard in _STAGES:
        print(f"[fuse] {' '.join(args)}", flush=True)
        # Cap BLAS/OpenMP threads per stage. Unpinned, each MS3D stage spawns ~140
        # threads sized to the whole box; with several routes fusing concurrently that
        # is hundreds of threads on 40 cores and the machine burns ~59% of its CPU in
        # kernel spin-wait while only ~16 cores do real work. Same fix as detect.py.
        env = dict(os.environ, OMP_NUM_THREADS="10", MKL_NUM_THREADS="10",
                   OPENBLAS_NUM_THREADS="10", NUMEXPR_NUM_THREADS="10")
        rc = subprocess.run([cfg.ms3d.python, *args, "--ps_cfg", ps_config], env=env,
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
    if cfg.data.ego_rect is not None:
        _strip_ego(str(final), cfg.data.ego_rect, cfg.data.ego_strip_neg_only)
    print(f"[fuse] done -> {final}", flush=True)
    return str(final)
