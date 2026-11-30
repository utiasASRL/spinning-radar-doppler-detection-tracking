"""Run MCTrack over radar detections.

MCTrack is not lidar-coupled: `lidar_gt.mctrack.run_offline_tracking` hands it a generic
world-frame box list, so radar detections drive it through the same path. This module is
the radar-side equivalent -- detections CSV -> world -> MCTrack -> tracked boxes back in
the radar frame, written with the transfer CSV's exact schema so predictions and labels
are directly comparable.

Runs in the `ms3d` env (ct_track + pysteam + pyboreas + motmetrics); no torch needed,
because inference already happened and its boxes are on disk.

Yaw conventions, the one thing that will silently ruin the output:
  * detection dumps (radar_det Evaluator) store STANDARD CCW yaw
  * the transfer GT CSV stores the NEGATED boreas convention
`--gt` selects the reader, so pass it when the input is a transfer CSV.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from lidar_gt.boxes import Boxes
from lidar_gt.mctrack import _to_baseversion

from .frames import RadarWorld

HEADER = "frame,track_id,x,y,z,l,w,h,yaw,score,vx,vy"


def read_dets(path: str, score_thr: float = 0.0, gt: bool = False):
    """-> {frame_id: Boxes} in the radar frame, yaw standard CCW."""
    by = defaultdict(list)
    with open(path) as f:
        cols = {h: i for i, h in enumerate(next(f).rstrip("\n").split(","))}
        for line in f:
            if not line.strip():
                continue
            q = line.rstrip("\n").split(",")
            s = float(q[cols["score"]])
            if s < score_thr:
                continue
            yaw = float(q[cols["yaw"]])
            if gt:
                yaw = -yaw                      # boreas phi_ol -> standard CCW
            v = ([float(q[cols["vx"]]), float(q[cols["vy"]])]
                 if "vx" in cols and "vy" in cols else [0.0, 0.0])
            by[q[cols["frame"]]].append(
                [float(q[cols[k]]) for k in ("x", "y", "z", "l", "w", "h")] + [yaw, s] + v)
    out = {}
    for fid, rows in by.items():
        a = np.array(rows, dtype=float)
        out[fid] = Boxes(a[:, :7], scores=a[:, 7], labels=["Vehicle"] * len(a),
                         velocities=a[:, 8:10])
    return out


def run(det_csv, seq, data_root, out_csv, mctrack_root, mctrack_cfg, mctrack_python,
        score_thr=0.0, gt=False, seed_velocity=False):
    rw = RadarWorld(data_root, seq)
    dets = read_dets(det_csv, score_thr, gt)
    fids = [f for f in rw.frame_ids() if f in dets]
    print(f"[track] {seq}: {len(fids)} frames, "
          f"{sum(len(dets[f]) for f in fids)} boxes (score >= {score_thr}), "
          f"velocity prior = {'measured' if seed_velocity else '[0,0] (lidar-matching baseline)'}",
          flush=True)

    scene, times = {"frames": []}, {}
    for idx, fid in enumerate(fids):
        w, t = rw.to_world(fid, dets[fid])
        times[idx] = (fid, t)
        bb = []
        for i in range(len(w)):
            d = _to_baseversion(w.boxes[i], w.scores[i])
            # BASELINE (default): leave global_velocity at [0, 0], exactly as the lidar
            # MS3D->MCTrack stage does, so this run is directly comparable to it and to a
            # future run that supplies estimated velocity. Seeding it measurably helps
            # (0.9% vs 67% singleton tracks on GT input) but would confound that
            # comparison, so it is opt-in, never automatic.
            if seed_velocity and w.velocities is not None:
                d["global_velocity"] = [float(w.velocities[i, 0]), float(w.velocities[i, 1])]
            bb.append(d)
        scene["frames"].append({"frame_id": idx,
                                "timestamp": float(t.mean()) if len(t) else int(fid) / 1e6,
                                "bboxes": bb})

    with tempfile.TemporaryDirectory() as td:
        base, res = Path(td) / "base.json", Path(td) / "res.json"
        json.dump(scene, open(base, "w"))
        runner = Path(__import__("lidar_gt").__file__).parent / "mctrack_runner.py"
        subprocess.run([mctrack_python, str(runner),
                        "--mctrack_root", str(Path(mctrack_root).resolve()),
                        "--base_json", str(base),
                        "--cfg", str(Path(mctrack_cfg).resolve()),
                        "--out", str(res)], check=True)
        result = json.load(open(res))

    n_rows = 0
    with open(out_csv, "w") as f:
        f.write(HEADER + "\n")
        for idx, fid in enumerate(fids):
            rows = result.get(str(idx), [])
            if not rows:
                continue
            fid_s, t = times[idx]
            world = Boxes(np.array([r["box"] for r in rows]),
                          scores=[r["score"] for r in rows],
                          labels=["Vehicle"] * len(rows),
                          track_ids=[r["track_id"] for r in rows])
            # MCTrack may add interpolated boxes, so its row count can exceed the input's:
            # give the extras the frame's mean sweep time rather than dropping them.
            tt = np.full(len(rows), float(t.mean()) if len(t) else 0.0)
            tt[:min(len(t), len(rows))] = t[:min(len(t), len(rows))]
            rad = rw.to_radar(world, tt)
            for i in range(len(rad)):
                x, y, z, l, w_, h, yaw = rad.boxes[i]
                # MCTrack reports velocity in the WORLD frame; the transfer GT stores it
                # in radar axes. Rotate before writing, or the two are never comparable
                # (differencing them gives an MAE dominated by absolute vehicle speed).
                vw = np.asarray(rows[i].get("velocity", [0.0, 0.0])[:2], dtype=float)
                R = np.linalg.inv(rw.pose(float(tt[i])))[:3, :3]
                vx, vy = (R @ np.array([vw[0], vw[1], 0.0]))[:2]
                f.write(f"{fid_s},{int(rad.track_ids[i])},{x!r},{y!r},{z!r},{l!r},{w_!r},"
                        f"{h!r},{-yaw!r},{float(rad.scores[i])!r},{vx!r},{vy!r}\n")
                n_rows += 1
    ntr = len({r["track_id"] for v in result.values() for r in v})
    print(f"[track] {seq}: {ntr} tracks, {n_rows} boxes -> {out_csv}", flush=True)
    return {"seq": seq, "frames": len(fids), "tracks": ntr, "boxes": n_rows,
            "out": str(out_csv)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default="/raid/exi/radar_track_out/data_root")
    ap.add_argument("--score-thr", type=float, default=0.0)
    ap.add_argument("--gt", action="store_true", help="input is a transfer GT csv (negated yaw)")
    ap.add_argument("--seed-velocity", action="store_true",
                    help="seed MCTrack with per-box velocity instead of the lidar-matching "
                         "[0,0] prior (off = baseline)")
    repo = Path(__file__).resolve().parents[4]             # .../RADAR_Detection/src/radar_det/track
    ap.add_argument("--mctrack-root",
                    default=str(repo / "LIDAR_Groundtruth" / "third_party" / "MCTrack"))
    ap.add_argument("--mctrack-cfg",
                    default=str(repo / "RADAR_Detection" / "configs" / "mctrack_radar.yaml"))
    ap.add_argument("--mctrack-python", default="/home/exi/miniconda3/envs/mctrack/bin/python")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    run(a.dets, a.seq, a.data_root, a.out, a.mctrack_root, a.mctrack_cfg,
        a.mctrack_python, a.score_thr, a.gt, a.seed_velocity)


if __name__ == "__main__":
    sys.exit(main())
