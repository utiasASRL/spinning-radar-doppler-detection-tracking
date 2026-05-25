"""Convert MS3D++ tracks (Boreas pseudolabels) into DetZero refiner input.

DetZero's refiner reads per-class, per-sequence pkls under
  {data_root}/refining/{class_name}/{seq_id}.pkl

Each pkl is a dict {obj_id: obj_info} where obj_info has:
  sequence_name : str
  obj_id        : int
  name          : str  ('Vehicle' | 'Pedestrian')
  state         : str  ('static' | 'dynamic')
  boxes_global  : (N, 7) float32  [x, y, z, dx, dy, dz, yaw]
  score         : (N,)   float32
  sample_idx    : list[str]       per-frame index (zero-padded e.g. '0001')
  hit           : (N,)   uint8    1 if real detection, 0 if KF-prediction (best-effort)
  pose          : (N, 4, 4)        T_world_lidar per frame
  matched       : (N,)   bool     all True at inference
  matched_tracklet : bool         True
  pts           : list[(M_i, 4)]  per-frame cropped points in GLOBAL frame (xyz, intensity_tanh)
  gt_boxes_global, gt_obj_id, gt_name : zeros / None at inference

MS3D++ side:
  - tracks_world_veh_all.pkl    : {tid: {'boxes': [Nx9], 'frame_id': [N str]}}
  - tracks_world_veh_static.pkl : same schema (after temporal_refinement: also 'frameid_to_propboxes', 'motion_state', ...)
  - tracks_world_ped.pkl        : same schema
  - Boreas seq pkl              : list of {'frame_id': str, 'sample_idx': int, 'lidar_path': str, 'pose': 4x4}
  - lidar_odom.npy              : (N, 4, 4) world-from-lidar per frame index

We add SHIFT_COOR (= +z 2.0 in Boreas config) to lidar points before cropping
since MS3D tracker boxes are in the +z-shifted world frame.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np


# -----------------------------------------------------------------------------
# Lidar loading
# -----------------------------------------------------------------------------

def load_pcd_points(path: str) -> np.ndarray:
    """Load Boreas .pcd into (N, 4) array with synthetic intensity=1.0.

    Boreas .pcd only carries xyz; we synthesize intensity so DetZero's
    point encoder (which expects an intensity channel) has something to
    read.
    """
    import open3d as o3d

    pcd = o3d.io.read_point_cloud(path)
    xyz = np.asarray(pcd.points, dtype=np.float32)
    if xyz.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    intensity = np.ones((xyz.shape[0], 1), dtype=np.float32)
    return np.concatenate([xyz, intensity], axis=1)


# -----------------------------------------------------------------------------
# Box geometry / point-in-box
# -----------------------------------------------------------------------------

def points_in_boxes_cpu(points_xyz: np.ndarray, boxes: np.ndarray,
                        enlarge_scale: float = 1.1) -> List[np.ndarray]:
    """For each box, return indices of points inside the (optionally enlarged)
    oriented box. Pure CPU implementation so we don't drag the DetZero CUDA op
    into the adapter (we only need it at preprocess time).

    points_xyz : (P, 3)
    boxes      : (B, 7) [x, y, z, dx, dy, dz, yaw]
    enlarge_scale : scale-up factor applied to dx, dy, dz before testing.
    Returns: list[B] of np.ndarray of point indices.
    """
    out: List[np.ndarray] = []
    if points_xyz.size == 0 or boxes.size == 0:
        return [np.empty(0, dtype=np.int64) for _ in range(boxes.shape[0])]

    P = points_xyz.shape[0]
    for box in boxes:
        cx, cy, cz, dx, dy, dz, yaw = box[:7]
        hx, hy, hz = (dx * enlarge_scale) * 0.5, (dy * enlarge_scale) * 0.5, (dz * enlarge_scale) * 0.5
        # Translate
        local = points_xyz - np.array([cx, cy, cz], dtype=points_xyz.dtype)
        # Rotate by -yaw around z
        c, s = np.cos(-yaw), np.sin(-yaw)
        x_l = local[:, 0] * c - local[:, 1] * s
        y_l = local[:, 0] * s + local[:, 1] * c
        z_l = local[:, 2]
        mask = (np.abs(x_l) <= hx) & (np.abs(y_l) <= hy) & (np.abs(z_l) <= hz)
        out.append(np.flatnonzero(mask))
    return out


# -----------------------------------------------------------------------------
# Boreas sequence loader
# -----------------------------------------------------------------------------

def load_boreas_seq(seq_dir: Path) -> Tuple[Dict[str, dict], np.ndarray, str]:
    """Returns (fid_to_info, poses, seq_name).

    fid_to_info : {frame_id_str: {'sample_idx': int, 'lidar_path': str, 'pose': 4x4}}
    poses       : (N, 4, 4) — same as 'pose' field but indexable by sample_idx
    seq_name    : the dir name
    """
    seq_pkl = next(seq_dir.glob("*.pkl"))
    odom = seq_dir / "lidar_odom.npy"
    if not odom.is_file():
        raise FileNotFoundError(f"missing {odom}")
    poses = np.load(str(odom))
    with open(seq_pkl, "rb") as f:
        seq_info = pickle.load(f)
    fid_to_info: Dict[str, dict] = {}
    for entry in seq_info:
        fid_to_info[str(entry["frame_id"])] = {
            "sample_idx": entry["point_cloud"]["sample_idx"],
            "lidar_path": entry["lidar_path"],
            "pose": poses[entry["point_cloud"]["sample_idx"]],
        }
    return fid_to_info, poses, seq_dir.name


# -----------------------------------------------------------------------------
# Track filtering
# -----------------------------------------------------------------------------

def _track_to_records(track: dict, prefer_keys: Iterable[str]) -> List[Tuple[str, np.ndarray]]:
    """Extract per-frame (frame_id, box9) records from one MS3D track dict.

    Prefer the most-refined per-frame box dict available (e.g.
    frameid_to_propboxes for static after temporal_refinement); fall back
    to the raw ('frame_id', 'boxes') list.
    """
    for key in prefer_keys:
        if key in track and len(track[key]) > 0:
            return [(str(fid), np.asarray(box)) for fid, box in track[key].items()]
    fids = track.get("frame_id", [])
    boxes = track.get("boxes", [])
    return [(str(fid), np.asarray(box)) for fid, box in zip(fids, boxes)]


# -----------------------------------------------------------------------------
# Main adapter
# -----------------------------------------------------------------------------

# Per-source offset for cross-source ID uniqueness (matches the renderer's bridge).
ID_OFFSETS = {
    "veh_all": 0,
    "veh_static": 1_000_000,
    "ped": 2_000_000,
}

# (filename, name, state, prefer_box_keys)
SOURCES = [
    ("tracks_world_veh_all.pkl",    "Vehicle",    "dynamic", ("frameid_to_box",)),
    ("tracks_world_veh_static.pkl", "Vehicle",    "static",  ("frameid_to_propboxes", "frameid_to_rollingkde", "frameid_to_box")),
    ("tracks_world_ped.pkl",        "Pedestrian", "dynamic", ("frameid_to_box",)),
]


def build_detzero_inputs(
    tracks_dir: Path,
    seq_dir: Path,
    out_root: Path,
    *,
    shift_coor_z: float = 2.0,
    enlarge_scale: float = 1.1,
    min_track_len: int = 2,
    max_track_len: int = 200,
    only_frames: Optional[Iterable[str]] = None,
) -> None:
    # DetZero PRM crashes when len(traj) > QUERY_NUM (=200): its dataset class
    # tries np.zeros((QUERY_NUM - box_num, ...)) and gets a negative dim. Cap
    # long tracks by evenly subsampling to max_track_len frames.
    """Build DetZero per-class per-seq pkls under `out_root/refining/{class}/`."""
    fid_to_info, poses, seq_name = load_boreas_seq(seq_dir)
    sample_idx_to_fid = {info["sample_idx"]: fid for fid, info in fid_to_info.items()}

    only_frames_set = set(map(str, only_frames)) if only_frames is not None else None

    # Lidar cache: avoid re-loading the same .pcd for multiple tracks.
    # Cached lidar is already in WORLD coords (lidar -> SHIFT_COOR z -> pose ->
    # world), matching MS3D's track-box reference frame.
    lidar_cache: Dict[str, np.ndarray] = {}

    def get_lidar_world(fid: str) -> np.ndarray:
        if fid in lidar_cache:
            return lidar_cache[fid]
        pts = load_pcd_points(fid_to_info[fid]["lidar_path"])
        if pts.size == 0:
            lidar_cache[fid] = pts
            return pts
        # 1. apply SHIFT_COOR (Boreas: lidar_z + 2 to match MS3D's reference)
        pts[:, 2] += shift_coor_z
        # 2. transform to world via T_world_lidar
        pose = fid_to_info[fid]["pose"]  # (4, 4)
        xyz_h = np.concatenate([pts[:, :3], np.ones((pts.shape[0], 1), dtype=pts.dtype)], axis=1)
        xyz_w = xyz_h @ pose.T
        pts_world = np.concatenate([xyz_w[:, :3], pts[:, 3:]], axis=1).astype(np.float32)
        lidar_cache[fid] = pts_world
        return pts_world

    # Track per-class accumulators
    out_classes: Dict[str, Dict[int, dict]] = {"Vehicle": {}, "Pedestrian": {}}

    for fname, name, state, prefer_keys in SOURCES:
        tpath = tracks_dir / fname
        if not tpath.is_file():
            print(f"[boreas_to_detzero] missing {tpath}, skipping")
            continue
        with open(tpath, "rb") as f:
            tracks = pickle.load(f)
        if "veh_static" in fname:
            offset = ID_OFFSETS["veh_static"]
        elif "ped" in fname:
            offset = ID_OFFSETS["ped"]
        else:
            offset = ID_OFFSETS["veh_all"]

        n_kept = 0
        n_dropped = 0
        for tid, t in tracks.items():
            if not isinstance(t, dict):
                continue
            records = _track_to_records(t, prefer_keys)
            # Filter to only the requested frame window
            if only_frames_set is not None:
                records = [(fid, b) for fid, b in records if fid in only_frames_set]
            if len(records) < min_track_len:
                n_dropped += 1
                continue
            if len(records) > max_track_len:
                idxs = np.linspace(0, len(records) - 1, max_track_len, dtype=int)
                records = [records[i] for i in idxs]

            obj_id = int(tid) + offset

            boxes = np.stack([rec[1][:7] for rec in records]).astype(np.float32)
            scores = np.array([float(rec[1][8]) if len(rec[1]) > 8 else 1.0 for rec in records], dtype=np.float32)
            sample_idx_list = [str(fid_to_info[rec[0]]["sample_idx"]).zfill(4) for rec in records]
            poses_per_frame = np.stack([fid_to_info[rec[0]]["pose"] for rec in records]).astype(np.float32)

            # 'hit' as int8: detection-vs-prediction. We approximate via score:
            # raw scores < veh_pos_th typically indicate redundancy/KF-prediction.
            hits = (scores >= 0.8).astype(np.uint8)

            # Crop lidar points per frame (lidar already in world coords)
            pts_per_frame: List[np.ndarray] = []
            for rec_idx, (fid, _box) in enumerate(records):
                pts = get_lidar_world(fid)
                if pts.size == 0:
                    pts_per_frame.append(np.zeros((0, 4), dtype=np.float32))
                    continue
                idx_in_box = points_in_boxes_cpu(pts[:, :3], boxes[rec_idx:rec_idx + 1], enlarge_scale)
                pts_in_box = pts[idx_in_box[0]]
                # Match DetZero's point encoding: (x, y, z, tanh(intensity))
                if pts_in_box.shape[0] > 0:
                    pts_in_box = np.concatenate([pts_in_box[:, :3], np.tanh(pts_in_box[:, 3:4])], axis=1)
                pts_per_frame.append(pts_in_box.astype(np.float32))

            obj_info = {
                "sequence_name": seq_name,
                "obj_id": obj_id,
                "name": name,
                "state": state,
                "boxes_global": boxes,
                "score": scores,
                "sample_idx": sample_idx_list,
                "hit": hits,
                "pose": poses_per_frame,
                "matched": np.ones(len(records), dtype=bool),
                "matched_tracklet": True,
                "pts": pts_per_frame,
                "gt_boxes_global": np.zeros_like(boxes),
                "gt_obj_id": None,
                "gt_name": None,
            }
            out_classes[name][obj_id] = obj_info
            n_kept += 1
        print(f"[boreas_to_detzero] {fname}: kept {n_kept} tracks (dropped {n_dropped} below min_track_len={min_track_len})")

    # Write outputs
    for cls in ("Vehicle", "Pedestrian"):
        cls_dir = out_root / "refining" / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        out_path = cls_dir / f"{seq_name}.pkl"
        with open(out_path, "wb") as f:
            pickle.dump(out_classes[cls], f)
        print(f"[boreas_to_detzero] wrote {out_path}  ({len(out_classes[cls])} objects)")

    # ImageSets/val.txt
    imgsets = out_root / "ImageSets"
    imgsets.mkdir(parents=True, exist_ok=True)
    val_path = imgsets / "val.txt"
    val_path.write_text(seq_name + "\n")
    print(f"[boreas_to_detzero] wrote {val_path}")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="MS3D tracks -> DetZero refiner input")
    p.add_argument("--tracks-dir", type=Path, required=True,
                   help="MS3D ps_labels directory containing tracks_world_*.pkl + final_ps_dict.pkl")
    p.add_argument("--seq-dir", type=Path, required=True,
                   help="Boreas workdir sequence dir (with seq.pkl + lidar_odom.npy + lidar/)")
    p.add_argument("--out-root", type=Path, required=True,
                   help="Output data root (DetZero will read from {out-root}/refining/...)")
    p.add_argument("--frame-range", type=str, default=None,
                   help="Optional 'start,end' (sample_idx). Only include tracks intersecting this range.")
    p.add_argument("--shift-coor-z", type=float, default=2.0,
                   help="MS3D SHIFT_COOR z offset (Boreas default 2.0)")
    p.add_argument("--enlarge-scale", type=float, default=1.1,
                   help="Box enlargement for point cropping (DetZero default 1.1)")
    p.add_argument("--min-track-len", type=int, default=2,
                   help="Drop tracks with fewer than this many frames in window")
    p.add_argument("--max-track-len", type=int, default=200,
                   help="Cap track length to this (DetZero PRM crashes >QUERY_NUM=200)")
    args = p.parse_args()

    only_frames = None
    if args.frame_range:
        start, end = map(int, args.frame_range.split(","))
        # Map sample_idx -> frame_id strings via the seq pkl
        seq_pkl = next(args.seq_dir.glob("*.pkl"))
        with open(seq_pkl, "rb") as f:
            seq_info = pickle.load(f)
        only_frames = [str(s["frame_id"]) for s in seq_info
                       if start <= s["point_cloud"]["sample_idx"] < end]
        print(f"[boreas_to_detzero] frame-range {start}..{end} -> {len(only_frames)} frame_ids")

    build_detzero_inputs(
        tracks_dir=args.tracks_dir,
        seq_dir=args.seq_dir,
        out_root=args.out_root,
        shift_coor_z=args.shift_coor_z,
        enlarge_scale=args.enlarge_scale,
        min_track_len=args.min_track_len,
        max_track_len=args.max_track_len,
        only_frames=only_frames,
    )


if __name__ == "__main__":
    main()
