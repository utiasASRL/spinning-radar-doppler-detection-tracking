"""Stage 2 — run the 36-view detection sweep that feeds KBF fusion.

Six heads (waymo-FT anchor+center, lyft anchor+center, nuscenes anchor+center)
x {1,2,4} sweeps x {no-TTA, rwf_rwr} = 36 detection views. Each view is one MS3D
``test.py`` inference; we vehicle-filter the result and collect the paths into the
``ensemble_detections.txt`` the fusion stage consumes.

We invoke MS3D's ``test.py`` as a black box with the exact flags validated on the
route run. The one fix vs the old scratch script: ``eval_tag`` is namespaced by
``head.name`` so anchor/center views no longer collide (the scratch run silently
collapsed 36 -> 18; see the README / git history).

Requires GPUs and the ``ms3d`` conda env (cfg.ms3d.python). Views are sharded
round-robin across cfg.detect.gpus and run concurrently.
"""
from __future__ import annotations
import glob
import os
import pickle
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Tuple
import numpy as np

from .util.config import PipelineCfg

# eval-time overrides: treat the labelling clip as an unlabelled inference target.
_SET = ["DATA_CONFIG_TAR.DATA_SPLIT.test", "train",
        "MODEL.POST_PROCESSING.EVAL_METRIC", "none"]


def vehicle_filter(pkl_path: str, ego_rect=None) -> str:
    """Keep only Vehicle boxes and drop the ego-car box. With the vehicle-aligned
    rotation on, ``ego_rect`` = [x0,x1,y0,y1] is the ego footprint IN THE ROTATED
    detection frame (the ego is axis-aligned there). Without it, fall back to the
    original lidar-frame footprint (x in [-0.902, 1.892], y in [-0.66, 0.66],
    +0.5 m margin). Writes ``*_veh.pkl`` next to the input.
    Logic was changed from a 3m circle radius which could be too large."""
    data = pickle.load(open(pkl_path, "rb"))
    out = []
    for fr in data:
        m = np.array([n == "Vehicle" for n in fr["name"]], dtype=bool)
        b = fr.get("boxes_lidar")
        if b is not None and len(b):
            if ego_rect is not None:
                x0, x1, y0, y1 = ego_rect
                ego = (b[:, 0] >= x0) & (b[:, 0] <= x1) & (b[:, 1] >= y0) & (b[:, 1] <= y1)
            else:
                ego = (np.abs(b[:, 0] - 0.495) <= 1.897) & (np.abs(b[:, 1]) <= 1.16)
            m &= ~ego
        out.append({k: (v[m] if isinstance(v, np.ndarray) and v.shape[:1] == m.shape else v)
                    for k, v in fr.items()})
    o = pkl_path.replace(".pkl", "_veh.pkl")
    pickle.dump(out, open(o, "wb"))
    return o


def _views(cfg: PipelineCfg) -> List[Tuple]:
    """Enumerate (head, sweeps, tta, eval_tag) for all 36 views. The eval_tag is
    namespaced by head AND sequence: MS3D writes result.pkl under the *model's*
    output tree, not the target dataset's, so two sequences sharing a tag would
    overwrite each other (and the glob below would pick the wrong one)."""
    tasks = []
    for h in cfg.detect.heads:
        for sw in cfg.detect.sweeps:
            for tta in cfg.detect.tta:
                et = f"{cfg.dataset.seq_name}_{h.name}_s{sw}_{tta['tag']}"
                tasks.append((h, sw, tta["val"], et))
    return tasks


def run_detection(cfg: PipelineCfg, dets_txt: str, force: bool = False) -> str:
    """Run every view, vehicle-filter it, and write the ensemble list to
    ``dets_txt`` (one ``path,1,1,1`` line per view). Views whose ``*_veh.pkl``
    already exists are skipped unless ``force`` — an interrupted sweep resumes
    instead of redoing hours of inference. Returns dets_txt."""
    tools = cfg.ms3d.tools
    # absolute: MS3D tools run with cwd=tools, so the paths we glob and hand to
    # fusion must be absolute (a relative out_root breaks the fusion stage).
    out_root = str(Path(cfg.ms3d.root).resolve() / "output")
    data_path = f"../data/{cfg.dataset.seq_name}"
    tasks = _views(cfg)
    gpus = cfg.detect.gpus
    buckets = {g: [] for g in gpus}
    for i, t in enumerate(tasks):
        buckets[gpus[i % len(gpus)]].append(t)
    produced = {}

    def run_gpu(gpu):
        for h, sw, tta, et in buckets[gpu]:
            done = glob.glob(f"{out_root}/**/{et}/result_veh.pkl", recursive=True)
            if done and not force:
                produced[et] = done[0]
                print(f"[detect] GPU{gpu} SKIP {et} (already done)", flush=True)
                continue
            print(f"[detect] GPU{gpu} START {et}", flush=True)
            cmd = [cfg.ms3d.python, "test.py",
                   "--cfg_file", cfg.ms3d.abspath(h.cfg), "--ckpt", cfg.ms3d.abspath(h.ckpt),
                   "--target_dataset", "custom", "--sweeps", str(sw), "--use_tta", str(tta),
                   "--custom_target_scenes", "--extra_tag", h.extra_tag, "--eval_tag", et,
                   "--batch_size", str(cfg.detect.batch_size), "--workers", str(cfg.detect.workers),
                   "--set", *_SET, "DATA_CONFIG_TAR.DATA_PATH", data_path]
            # Cap BLAS/OpenMP threads per view. Unpinned, each test.py spawns ~40 threads
            # (one per core); with one view per GPU plus other pipeline stages that is 100+
            # threads on 40 cores, and the box burns >50% of its CPU in kernel spin-wait
            # while the GPUs sit starved. Measured: 0.32 GPU-s/frame-view oversubscribed
            # vs 0.19 isolated. Each view only uses ~6 cores productively.
            r = subprocess.run(cmd, cwd=tools,
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
                                        OMP_NUM_THREADS="6", MKL_NUM_THREADS="6",
                                        OPENBLAS_NUM_THREADS="6", NUMEXPR_NUM_THREADS="6"),
                               stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            if r.returncode != 0:
                raise RuntimeError(f"detection view {et} failed (rc={r.returncode})")
            hits = glob.glob(f"{out_root}/**/{et}/result.pkl", recursive=True)
            if not hits:
                raise RuntimeError(f"no result.pkl for view {et}")
            produced[et] = vehicle_filter(hits[0], cfg.data.ego_rect)
            print(f"[detect] GPU{gpu} DONE {et}", flush=True)

    print(f"[detect] {len(tasks)} views across GPUs {gpus}", flush=True)
    with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
        list(ex.map(run_gpu, gpus))

    Path(dets_txt).parent.mkdir(parents=True, exist_ok=True)
    with open(dets_txt, "w") as f:
        for et in sorted(produced):
            f.write(produced[et] + ",1,1,1\n")
    print(f"[detect] wrote {len(produced)} views -> {dets_txt}", flush=True)
    return dets_txt
