"""Stage 3b — re-track the fused labels with MCTrack's offline tracker.

MS3D's ``final_ps_dict.pkl`` is per-frame boxes with no persistent identity (its
internal SimpleTrack IDs are dropped at the final NMS merge). This stage runs
MCTrack in offline (GLOBAL) mode over those boxes to:

  * attach a persistent ``track_id`` to every box (enables MOTA/IDF1 eval),
  * fill short occlusion gaps by interpolation,
  * re-score each box by track-level evidence (a consistent detection inside a
    confident track is promoted; a whole track below GLOBAL_TRACK_SCORE is cut),
  * emit a Kalman-estimated world velocity per box.

MCTrack tracks in a world-anchored frame, so we lift the (vehicle-aligned)
lidar-frame boxes to world via the ego pose, track, then map the trajectory
boxes back into the exact ``final_ps`` frame/schema (rotated lidar, SHIFT_COOR-
shifted z) so ``load_ms3d_labels`` / render / eval consume the output unchanged.
The MCTrack tracker runs in its own conda env via ``mctrack_runner.py`` (we never
import or edit MCTrack here); I/O is BaseVersion / result JSON in a scratch dir.
"""
from __future__ import annotations
import json
import pickle
import subprocess
from pathlib import Path

import numpy as np

from .boxes import Boxes
from .data import BoreasData
from .detectors import load_ms3d_labels
from .util.config import PipelineCfg
from .util.transforms import rot_z

_VEHICLE_TO_CAR = {"Vehicle": "car"}            # MS3D class name -> MCTrack category
_CLS_ID = 1                                     # write-back cls id for "car" (final_ps convention)
_CONF_TH = 0.8                                  # MS3D-style two-tier: cls +1 if track score >= this,
                                                # -1 (unconfident) otherwise. The MCTrack keep-floor
                                                # (GLOBAL_TRACK_SCORE in the cfg) drops tracks below ~0.5.


def _frame_ids(cfg: PipelineCfg, present: set) -> list:
    data_fids = BoreasData(cfg.data.root, cfg.data.sequence).frame_ids()
    if cfg.data.frame_range:
        data_fids = data_fids[cfg.data.frame_range[0]:cfg.data.frame_range[1]]
    return [f for f in data_fids if f in present]


def _quat_from_yaw(yaw: float) -> list:
    return [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]


def _to_baseversion(box: np.ndarray, score: float) -> dict:
    x, y, z, l, w, h, yaw = [float(v) for v in box]
    return {
        "category": "car",
        "detection_score": float(np.clip(score, 1e-4, 1 - 1e-4)),
        "lwh": [l, w, h],
        "global_xyz": [x, y, z],
        "global_orientation": _quat_from_yaw(yaw),
        "global_yaw": yaw,
        "global_velocity": [0.0, 0.0],
        "global_acceleration": [0.0, 0.0],
        "bbox_image": {},
    }


def run_offline_tracking(cfg: PipelineCfg, out_name: str = "final_ps_dict_mctrack.pkl") -> str:
    """Run MCTrack offline over final_ps_dict.pkl; write `out_name` alongside it."""
    save_dir = Path(cfg.fusion["save_dir"])
    final = save_dir / "final_ps_dict.pkl"
    if not final.exists():
        raise FileNotFoundError(f"{final} missing — run `fuse` first")
    deg = cfg.data.rotate_deg
    shift_z = cfg.fusion.get("shift_coor", 2.05)

    # final_ps -> rotated-lidar Boxes (z un-shifted), then -> true lidar -> world
    raw = load_ms3d_labels(str(final), shift_z=shift_z)
    data = BoreasData(cfg.data.root, cfg.data.sequence)
    fids = _frame_ids(cfg, set(raw))
    poses = {f: data.pose(f) for f in fids}
    unrot = rot_z(-deg) if deg else np.eye(4)

    scene = {"frames": []}
    for idx, f in enumerate(fids):
        b = raw[f].transform(unrot).transform(poses[f])            # rotated-lidar -> world
        bboxes = [_to_baseversion(b.boxes[i], b.scores[i])
                  for i in range(len(b)) if b.labels[i] in _VEHICLE_TO_CAR]
        scene["frames"].append({"frame_id": idx, "timestamp": int(f) / 1e6, "bboxes": bboxes})

    # ---- run MCTrack in its own env over JSON ----
    scratch = save_dir / "mctrack"
    scratch.mkdir(exist_ok=True)
    base_json, res_json = scratch / "baseversion.json", scratch / "result.json"
    json.dump(scene, open(base_json, "w"))
    runner = Path(__file__).with_name("mctrack_runner.py")
    cmd = [cfg.mctrack.python, str(runner),
           "--mctrack_root", str(Path(cfg.mctrack.root).resolve()),
           "--base_json", str(base_json), "--cfg", str(Path(cfg.mctrack.config).resolve()),
           "--out", str(res_json)]
    print(f"[mctrack] tracking {len(fids)} frames -> {res_json}", flush=True)
    subprocess.run(cmd, check=True)
    result = json.load(open(res_json))

    # ---- world trajectory boxes -> back into final_ps frame/schema ----
    rerot = rot_z(deg) if deg else np.eye(4)
    out = {}
    for idx, f in enumerate(fids):
        rows = result.get(str(idx), [])
        if not rows:
            out[f] = {"gt_boxes": np.zeros((0, 9)), "track_ids": np.zeros((0,), np.int64),
                      "global_velocity": np.zeros((0, 2))}
            continue
        world = Boxes(np.array([r["box"] for r in rows]),
                      scores=[r["score"] for r in rows])
        lidar = world.transform(np.linalg.inv(poses[f])).transform(rerot)  # world -> rotated lidar
        gb = np.zeros((len(rows), 9))
        gb[:, :7] = lidar.boxes
        gb[:, 2] += shift_z                                        # back to SHIFT_COOR-shifted frame
        gb[:, 8] = lidar.scores
        gb[:, 7] = np.where(lidar.scores >= _CONF_TH, _CLS_ID, -_CLS_ID)  # two-tier: +1 conf, -1 unconf
        out[f] = {"gt_boxes": gb,
                  "track_ids": np.array([r["track_id"] for r in rows], np.int64),
                  "global_velocity": np.array([r["velocity"] for r in rows])}

    dst = save_dir / out_name
    pickle.dump(out, open(dst, "wb"))
    nb = sum(len(v["track_ids"]) for v in out.values())
    nt = len({int(t) for v in out.values() for t in v["track_ids"]})
    print(f"[mctrack] done -> {dst}  ({nt} tracks, {nb} boxes over {len(fids)} frames)", flush=True)
    return str(dst)
