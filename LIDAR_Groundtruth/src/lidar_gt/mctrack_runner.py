"""MCTrack offline runner — executed in the `mctrack` conda env, not in-process.

The lidar_gt stage (``mctrack.py``) shells out to this script with the `mctrack`
interpreter (mirroring how ``fusion.py`` shells out to MS3D). It is the only code
that imports MCTrack's tracker, so the heavy/version-pinned MCTrack deps stay
isolated in their own env.

It reproduces MCTrack's ``main.run()`` GLOBAL (offline) path — per-frame tracking
then global post-processing (gap interpolation + track-score filtering) — but
builds ``Frame``/``BBox`` straight from our BaseVersion JSON, bypassing MCTrack's
dataset loader (which drags in nuscenes-devkit). We never edit MCTrack's source.

I/O is plain JSON, all boxes in the world frame the caller chose:
  in : {"frames": [{"frame_id": int, "timestamp": float, "bboxes": [BaseVersion bbox]}]}
  out: {"<frame_id>": [{"track_id", "box":[x,y,z,l,w,h,yaw], "score", "velocity":[vx,vy],
                        "is_interp"}]}
``score`` is the track-level confidence MCTrack assigns (sigmoid of the mean
log-odds over the track), uniform across the track's boxes — so a weak detection
inside a confident track is promoted, and a whole track below GLOBAL_TRACK_SCORE
is dropped.
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import sys
from functools import lru_cache

import numpy as np
import yaml


def _cache_box_corners(BBox):
    """Memoize the pure pose-to-corners calculation across association pairs."""
    original = BBox.transform_3dbox2corners

    @lru_cache(maxsize=8192)
    def corners(pose):
        return original(None, pose)

    def cached(self, global_xyz_lwh_yaw):
        # Return a fresh array, preserving the original mutation semantics.
        return corners(tuple(global_xyz_lwh_yaw)).copy()

    BBox.transform_3dbox2corners = cached


def _skip_unused_backpredict(matching, cfg):
    """Avoid a pure cost computation discarded by single-class Predict mode."""
    if len(cfg["CATEGORY_LIST"]) != 1:
        return
    category = cfg["CATEGORY_MAP_TO_NUMBER"][cfg["CATEGORY_LIST"][0]]
    if (cfg["MATCHING"]["BEV"]["COST_STATE"][category] != "Predict"
            or cfg["MATCHING"]["BEV"]["COST_MODE"][category] != "RO_GDIOU_3D"):
        return
    original = matching.cal_rotation_gdiou_inbev

    def cost(trk, det, settings, cal_flag=None):
        if cal_flag == "BackPredict":
            return 0.0  # Not read by cost_calculate_general in Predict mode.
        return original(trk, det, settings, cal_flag=cal_flag)

    matching.cal_rotation_gdiou_inbev = cost


def _build_frames(scene_frames, cfg, Frame, BBox):
    """Reproduce BaseVersionTrackingDataset.__getitem__ (minus the nuscenes NMS
    branch): category + offline input-score filtering, then wrap as Frames."""
    cat2num = cfg["CATEGORY_MAP_TO_NUMBER"]
    input_score = cfg["THRESHOLD"]["INPUT_SCORE"]["OFFLINE"]
    frames = []
    for fr in scene_frames:
        frame = Frame(frame_id=int(fr["frame_id"]), cur_sample_token="",
                      timestamp=fr.get("timestamp"), transform_matrix={})
        for bbox in fr["bboxes"]:
            if bbox["category"] not in cat2num:
                continue
            if bbox["detection_score"] <= input_score[cat2num[bbox["category"]]]:
                continue
            frame.bboxes.append(BBox(fr["frame_id"], bbox))
        frames.append(frame)
    return frames


def _track_score(traj):
    """Sigmoid of the track-mean log-odds set by Trajectory.filtering()."""
    s = traj.bboxes[0].det_score if traj.bboxes else -10000.0
    return 1.0 / (1.0 + math.exp(-max(min(s, 50.0), -50.0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mctrack_root", required=True)
    ap.add_argument("--base_json", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-corner-cache", action="store_true")
    ap.add_argument("--no-cost-shortcut", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, args.mctrack_root)
    from tracker.frame import Frame
    from tracker.bbox import BBox
    from tracker.base_tracker import Base3DTracker

    if not args.no_corner_cache:
        _cache_box_corners(BBox)

    cfg = yaml.load(open(args.cfg), Loader=yaml.Loader)
    if not args.no_cost_shortcut:
        import tracker.matching as matching
        _skip_unused_backpredict(matching, cfg)
    scene = json.load(open(args.base_json))
    frames = _build_frames(scene["frames"], cfg, Frame, BBox)

    tracker = Base3DTracker(cfg=cfg)
    per_frame = {}                       # frame_id -> {track_id: bbox} (pre-filtering snapshot)
    for frame in frames:
        out_traj = tracker.track_single_frame(frame)
        per_frame[frame.frame_id] = copy.deepcopy(out_traj)

    # ---- GLOBAL (offline) post-processing: gap interpolation + score filter ----
    trajs = tracker.post_processing()    # filtering() mutates each traj: mean-logit score + gap interp
    fids = [f.frame_id for f in frames]
    # Add each gap-fill box once. Iterating sorted track IDs preserves the
    # original per-frame insertion order without rescanning every trajectory
    # for every frame (quadratic in sequence length).
    for tid in sorted(trajs.keys()):
        for bbox in trajs[tid].bboxes:
            fid = bbox.frame_id
            if (bbox.is_interpolation and fid in per_frame
                    and tid not in per_frame[fid]):
                per_frame[fid][tid] = bbox
    keep = {tid: t for tid, t in trajs.items()
            if _track_score(t) > 0.0 and t.bboxes
            and t.bboxes[0].det_score > cfg["THRESHOLD"]["GLOBAL_TRACK_SCORE"]}
    track_score = {tid: _track_score(t) for tid, t in keep.items()}

    out = {}
    for fid in fids:
        rows = []
        for tid, bbox in per_frame[fid].items():
            if tid not in keep:          # dropped by global track-score filter
                continue
            rows.append({
                "track_id": int(tid),
                "box": [float(v) for v in bbox.global_xyz_lwh_yaw_fusion],
                "score": float(track_score[tid]),
                "velocity": [float(v) for v in bbox.global_velocity_fusion],
                "is_interp": bool(getattr(bbox, "is_interpolation", False)),
            })
        out[str(fid)] = rows
    json.dump(out, open(args.out, "w"))
    n = sum(len(v) for v in out.values())
    print(f"[mctrack_runner] {len(keep)} tracks, {n} boxes over {len(fids)} frames", flush=True)


if __name__ == "__main__":
    main()
