"""General overlay BEV video: GT + predicted boxes on ONE panel, with
absolute-velocity arrows for both.

Reusable for any model whose predictions can be loaded by a pred_adapter
(ms3d_pkl / openpcdet_pkl / per_frame_json). Predictions must carry track_ids
(apply --tracker if the source has none).

Absolute velocity: each track's box centre is transformed to the WORLD frame
using per-frame ego pose (applanix lidar_poses.csv), central-differenced over
time, then rotated back into the current frame for display. This exactly
accounts for ego motion (= "subtract ego velocity", done correctly).

CLI example:
  python -m scripts.render_overlay_video \\
    --pred-pkl /raid/.../ms3d_plus_sweep_winner_refined.pkl \\
    --pred-format ms3d_pkl --model-name ms3d_plus_sweep_winner_xyz \\
    --out-dir /raid/exi/eval/boreas_objects_v1/videos/phase6_overlay/ms3d_plus_sweep_winner_xyz \\
    --min-score 0.5 --arrow-color-mode speed
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict

import cv2
import numpy as np

sys.path.insert(0, "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/src")

from lidar_gt.datasets.boreas import load_boreas_points
from lidar_gt.evaluate import gt_loader, post_track, pred_adapters
from lidar_gt.viz.bev import render_bev_overlay

GT_ROOT = "/raid/exi/boreas-objects-v1"
POSES_CSV = "/raid/exi/boreas-objects-v1/applanix/lidar_poses.csv"
BEV_LIM = 80.0
FPS = 5


def load_ego_poses() -> Dict[int, tuple]:
    """ROSTime -> (easting, northing, heading)."""
    out = {}
    with open(POSES_CSV) as f:
        for row in csv.DictReader(f):
            out[int(row["ROSTime"])] = (
                float(row["easting"]), float(row["northing"]), float(row["heading"]))
    return out


def _R2d(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def compute_world_velocities(stream_boxes: Dict[str, dict], poses: Dict[int, tuple],
                             class_name="Car"):
    """For each track, central-difference world-frame box centre -> velocity.

    Returns: vel_world[track_id][frame_id] = (vx, vy) in world frame (m/s),
             plus speed[track_id][frame_id].
    """
    # Gather per-track (time_s, world_xy, frame_id)
    track_pts = defaultdict(list)
    for fid, entry in stream_boxes.items():
        if int(fid) not in poses:
            continue
        e, n, hd = poses[int(fid)]
        R = _R2d(-hd)   # -heading cancels ego motion best empirically (MS3D box frame ~90deg off pyboreas lidar frame)
        boxes = entry["boxes"]
        tids = entry["track_ids"]
        classes = entry["classes"]
        for i in range(boxes.shape[0]):
            if classes[i] != class_name or int(tids[i]) < 0:
                continue
            xy_lidar = boxes[i, :2].astype(np.float64)
            xy_world = R @ xy_lidar + np.array([e, n])
            t_s = int(fid) / 1e6
            track_pts[int(tids[i])].append((t_s, xy_world, str(fid)))

    vel_world = defaultdict(dict)
    speed = defaultdict(dict)
    for tid, pts in track_pts.items():
        pts.sort(key=lambda p: p[0])
        ts = np.array([p[0] for p in pts])
        xy = np.stack([p[1] for p in pts], axis=0)
        fids = [p[2] for p in pts]
        n = len(pts)
        for k in range(n):
            if n == 1:
                v = np.zeros(2)
            elif k == 0:
                dt = ts[1] - ts[0]
                v = (xy[1] - xy[0]) / dt if dt > 1e-6 else np.zeros(2)
            elif k == n - 1:
                dt = ts[k] - ts[k - 1]
                v = (xy[k] - xy[k - 1]) / dt if dt > 1e-6 else np.zeros(2)
            else:
                dt = ts[k + 1] - ts[k - 1]
                v = (xy[k + 1] - xy[k - 1]) / dt if dt > 1e-6 else np.zeros(2)
            vel_world[tid][fids[k]] = v
            speed[tid][fids[k]] = float(np.linalg.norm(v))
    return vel_world, speed


def within(boxes, *aux, lim=BEV_LIM):
    if boxes.shape[0] == 0:
        return (boxes, *aux)
    m = (np.abs(boxes[:, 0]) <= lim) & (np.abs(boxes[:, 1]) <= lim)
    out = (boxes[m],)
    for a in aux:
        out += (None if a is None else (a[m] if isinstance(a, np.ndarray) else [a[i] for i in range(len(a)) if m[i]]),)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred-pkl", required=True)
    p.add_argument("--pred-format", default="ms3d_pkl",
                   choices=("ms3d_pkl", "openpcdet_pkl", "per_frame_json"))
    p.add_argument("--shift-z", type=float, default=2.0)
    p.add_argument("--model-name", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--min-score", type=float, default=0.5)
    p.add_argument("--arrow-color-mode", default="radial_signed",
                   choices=("radial_signed", "speed", "radial"))
    p.add_argument("--apply-tracker", action="store_true",
                   help="apply post-hoc SimpleTrack with sweep-winner params")
    p.add_argument("--birth", type=float, default=0.7)
    p.add_argument("--dist", type=float, default=4.0)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*.jpg"):
        old.unlink()
    video_path = out_dir / f"{args.model_name}_overlay_vs_gt.mp4"

    print("[overlay] loading GT + preds + poses", flush=True)
    gt = gt_loader.load_gt(GT_ROOT, split="labelled", label_kind="tracking")
    pred_kwargs = {}
    if args.pred_format in ("ms3d_pkl", "openpcdet_pkl"):
        pred_kwargs["shift_z"] = args.shift_z
    preds = pred_adapters.load(args.pred_format, args.pred_pkl, **pred_kwargs)
    if args.apply_tracker:
        print(f"[overlay] applying SimpleTrack birth={args.birth} dist={args.dist}", flush=True)
        preds = post_track.apply_simpletrack(
            preds, gt_root=GT_ROOT, classes=("Car",),
            min_birth_score=args.birth, dist_threshold=args.dist,
            override_existing=True)
    poses = load_ego_poses()

    print("[overlay] computing world-frame velocities (pred only; GT has no arrows)", flush=True)
    pred_vw, pred_sp = compute_world_velocities(preds, poses, "Car")

    frames = sorted(set(gt.keys()) & set(preds.keys()), key=lambda s: int(s))
    print(f"[overlay] {len(frames)} frames", flush=True)
    lidar_root = Path(GT_ROOT) / "lidar"

    for nidx, fid in enumerate(frames, 1):
        bin_path = lidar_root / f"{fid}.bin"
        if not bin_path.is_file() or int(fid) not in poses:
            continue
        pts = load_boreas_points(bin_path, use_dim=4)
        _, _, hd = poses[int(fid)]
        Rinv = _R2d(-hd).T  

        # ---- predicted ----
        pe = preds[fid]
        if pe["boxes"].shape[0] > 0:
            m = (pe["classes"] == "Car") & (pe["scores"] >= args.min_score)
            pb = pe["boxes"][m]; ptid = pe["track_ids"][m]
        else:
            pb = np.zeros((0, 7), np.float32); ptid = np.zeros(0, np.int64)
        # velocity arrays aligned to pb
        pv_disp = np.zeros((pb.shape[0], 2)); psp = np.zeros(pb.shape[0])
        for i in range(pb.shape[0]):
            tid = int(ptid[i])
            v = pred_vw.get(tid, {}).get(fid)
            if v is not None:
                pv_disp[i] = Rinv @ v
                psp[i] = pred_sp[tid][fid]
        pb, ptid_l, pv_disp, psp = within(pb, ptid.tolist(), pv_disp, psp)

        # ---- GT ----
        ge = gt[fid]
        if ge["boxes"].shape[0] > 0:
            gm = ge["classes"] == "Car"
            gb = ge["boxes"][gm]; gtid = ge["track_ids"][gm]
        else:
            gb = np.zeros((0, 7), np.float32); gtid = np.zeros(0, np.int64)
        gb, gtid_l = within(gb, gtid.tolist())

        img = render_bev_overlay(
            points=pts,
            gt_boxes=gb, gt_track_ids=gtid_l,  # no GT arrows
            pred_boxes=pb, pred_track_ids=ptid_l, pred_vel_disp=pv_disp, pred_speed=psp,
            xlim=(-BEV_LIM, BEV_LIM), ylim=(-BEV_LIM, BEV_LIM),
            title=f"{args.model_name}  frame {fid}  (GT vs PRED overlay + abs-velocity)",
            arrow_color_mode=args.arrow_color_mode,
        )
        cv2.imwrite(str(frames_dir / f"{fid}.jpg"),
                    cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        if nidx % 50 == 0:
            print(f"  [{nidx}/{len(frames)}] {fid}", flush=True)

    jpgs = sorted(frames_dir.glob("*.jpg"))
    if not jpgs:
        print("[overlay] no frames", flush=True); return 1
    lst = frames_dir / "_inputs.txt"
    with open(lst, "w") as f:
        for fr in jpgs:
            f.write(f"file '{fr.name}'\nduration {1.0/FPS:.6f}\n")
        f.write(f"file '{jpgs[-1].name}'\n")
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-vsync", "vfr", "-pix_fmt", "yuv420p", "-c:v", "libx264",
                    "-preset", "medium", "-crf", "20", str(video_path)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    lst.unlink(missing_ok=True)
    print(f"[overlay] done: {video_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
