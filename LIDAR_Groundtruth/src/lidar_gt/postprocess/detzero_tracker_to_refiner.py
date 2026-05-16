"""Convert DetZero tracker output -> DetZero refiner input pkls.

DetZero tracker output (from `run_track.py --split test`):
  {seq_name: {tklet_id: {
      boxes_global: (N, 9),  # last 2 cols ignored; cols [:7] = [x,y,z,dx,dy,dz,yaw]
      name:         (N,) str ('Vehicle' | 'Pedestrian' | 'Cyclist'),
      score:        (N,) float,
      sample_idx:   (N,) str (zero-padded int),
      hit:          (N,) int,
      num_points:   (N,) float,
      obj_ids:      (N,) int,
      pose:         (N, 4, 4) float,
  }}}

DetZero refiner input (per-class per-seq pkl), per-object schema:
  sequence_name, obj_id, name, state ('static'|'dynamic'), boxes_global (N,7),
  score (N,), sample_idx (list[str]), hit (N,), pose (N,4,4),
  matched (N,) bool, matched_tracklet bool, pts (list[(M_i,4)] world-frame),
  gt_boxes_global (N,7) zeros, gt_obj_id None, gt_name None

Crops per-frame lidar points (after SHIFT_COOR z and transform to world frame)
to the enlarged box, same as MS3D side.

Static/dynamic state is computed from the box trajectory's xy variance.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from lidar_gt.postprocess.boreas_to_detzero import (
    load_pcd_points,
    points_in_boxes_cpu,
    load_boreas_seq,
)


def classify_motion(boxes7: np.ndarray, s2e_th: float = 2.0, var_th: float = 0.5) -> str:
    """Returns 'static' if the track's centroid barely moves, else 'dynamic'."""
    if boxes7.shape[0] < 2:
        return "static"
    xy = boxes7[:, :2]
    s2e = float(np.linalg.norm(xy[0] - xy[-1]))
    var = float(np.mean(np.var(xy, axis=0)))
    return "static" if (s2e < s2e_th and var < var_th) else "dynamic"


def build_refiner_inputs_from_tracker(
    tracker_pkl: Path,
    seq_dir: Path,
    out_root: Path,
    *,
    shift_coor_z: float = 2.0,
    enlarge_scale: float = 1.1,
    min_hits: int = 2,
    only_hit_frames: bool = False,
    keep_classes=("Vehicle", "Pedestrian"),
) -> None:
    fid_to_info, _poses, seq_name = load_boreas_seq(seq_dir)
    sidx_to_fid = {info["sample_idx"]: fid for fid, info in fid_to_info.items()}

    with open(tracker_pkl, "rb") as f:
        tracker_out = pickle.load(f)

    assert seq_name in tracker_out, f"seq {seq_name!r} not in tracker output ({list(tracker_out)})"
    tracks = tracker_out[seq_name]

    # Lidar cache: load world-frame lidar once per frame
    lidar_world_cache: Dict[str, np.ndarray] = {}

    def get_lidar_world(fid: str) -> np.ndarray:
        if fid in lidar_world_cache:
            return lidar_world_cache[fid]
        pts = load_pcd_points(fid_to_info[fid]["lidar_path"])
        if pts.size == 0:
            lidar_world_cache[fid] = pts
            return pts
        pts[:, 2] += shift_coor_z
        pose = fid_to_info[fid]["pose"]
        xyz_h = np.concatenate([pts[:, :3], np.ones((pts.shape[0], 1), dtype=pts.dtype)], axis=1)
        xyz_w = xyz_h @ pose.T
        pts_world = np.concatenate([xyz_w[:, :3], pts[:, 3:]], axis=1).astype(np.float32)
        lidar_world_cache[fid] = pts_world
        return pts_world

    out_classes: Dict[str, Dict[int, dict]] = {cls: {} for cls in keep_classes}

    n_total = 0
    n_kept = 0
    n_dropped_class = 0
    n_dropped_hit = 0
    for tid, t in tracks.items():
        n_total += 1
        # Extract per-frame info
        sample_idx_arr = np.asarray(t["sample_idx"])  # zero-padded strings
        # Convert to int sample_idx
        sidx_int = np.array([int(s) for s in sample_idx_arr])
        # Restrict to frames present in our seq
        valid_mask = np.array([s in sidx_to_fid for s in sidx_int])
        if valid_mask.sum() == 0:
            continue
        boxes_global = np.asarray(t["boxes_global"])[valid_mask, :7].astype(np.float32)
        score = np.asarray(t["score"])[valid_mask].astype(np.float32)
        hit = np.asarray(t["hit"])[valid_mask].astype(np.uint8)
        names = np.asarray(t["name"])[valid_mask]
        pose = np.asarray(t["pose"])[valid_mask].astype(np.float32)
        sidx_int = sidx_int[valid_mask]

        # Hit filter: require at least min_hits real detections
        if int(hit.sum()) < min_hits:
            n_dropped_hit += 1
            continue

        # only_hit_frames: drop KF/extrapolation frames from this track.
        # Refiner then sees only frames where the detector actually fired —
        # avoids feeding the refiner ghost trajectories.
        if only_hit_frames:
            keep_h = hit.astype(bool)
            boxes_global = boxes_global[keep_h]
            score = score[keep_h]
            hit = hit[keep_h]
            names = names[keep_h]
            pose = pose[keep_h]
            sidx_int = sidx_int[keep_h]

        # Majority class
        name_unique, name_counts = np.unique(names, return_counts=True)
        cls_name = str(name_unique[name_counts.argmax()])
        if cls_name not in keep_classes:
            n_dropped_class += 1
            continue

        # Motion classification
        state = classify_motion(boxes_global)

        # Build sample_idx list (zero-padded for DetZero refiner)
        sample_idx_list = [str(s).zfill(4) for s in sidx_int]

        # Crop lidar points per frame
        pts_per_frame: List[np.ndarray] = []
        for i, s in enumerate(sidx_int):
            fid = sidx_to_fid[int(s)]
            pts_w = get_lidar_world(fid)
            if pts_w.size == 0:
                pts_per_frame.append(np.zeros((0, 4), dtype=np.float32))
                continue
            idx_in_box = points_in_boxes_cpu(pts_w[:, :3], boxes_global[i:i + 1], enlarge_scale)
            pts_in = pts_w[idx_in_box[0]]
            if pts_in.shape[0] > 0:
                pts_in = np.concatenate([pts_in[:, :3], np.tanh(pts_in[:, 3:4])], axis=1)
            pts_per_frame.append(pts_in.astype(np.float32))

        obj_info = {
            "sequence_name": seq_name,
            "obj_id": int(tid),
            "name": cls_name,
            "state": state,
            "boxes_global": boxes_global,
            "score": score,
            "sample_idx": sample_idx_list,
            "hit": hit,
            "pose": pose,
            "matched": np.ones(len(sidx_int), dtype=bool),
            "matched_tracklet": True,
            "pts": pts_per_frame,
            "gt_boxes_global": np.zeros_like(boxes_global),
            "gt_obj_id": None,
            "gt_name": None,
        }
        out_classes[cls_name][int(tid)] = obj_info
        n_kept += 1

    print(f"[detzero_tracker_to_refiner] processed {n_total} tracks: kept {n_kept}, "
          f"dropped {n_dropped_class} non-target-class, dropped {n_dropped_hit} below min_hits={min_hits}")

    for cls in keep_classes:
        cls_dir = out_root / "refining" / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        out_path = cls_dir / f"{seq_name}.pkl"
        with open(out_path, "wb") as f:
            pickle.dump(out_classes[cls], f)
        print(f"[detzero_tracker_to_refiner] wrote {out_path}  ({len(out_classes[cls])} objects)")

    imgsets = out_root / "ImageSets"
    imgsets.mkdir(parents=True, exist_ok=True)
    (imgsets / "val.txt").write_text(seq_name + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tracker-pkl", type=Path, required=True,
                   help="DetZero tracker output pkl")
    p.add_argument("--seq-dir", type=Path, required=True,
                   help="Boreas workdir sequence dir")
    p.add_argument("--out-root", type=Path, required=True,
                   help="Output data root for DetZero refiner")
    p.add_argument("--shift-coor-z", type=float, default=2.0)
    p.add_argument("--enlarge-scale", type=float, default=1.1)
    p.add_argument("--min-hits", type=int, default=2,
                   help="Drop tracks with fewer than this many real detections")
    p.add_argument("--only-hit-frames", action="store_true",
                   help="Drop KF/extrapolation frames; refine only real-detection frames")
    args = p.parse_args()
    build_refiner_inputs_from_tracker(
        args.tracker_pkl, args.seq_dir, args.out_root,
        shift_coor_z=args.shift_coor_z,
        enlarge_scale=args.enlarge_scale,
        min_hits=args.min_hits,
        only_hit_frames=args.only_hit_frames,
    )


if __name__ == "__main__":
    main()
