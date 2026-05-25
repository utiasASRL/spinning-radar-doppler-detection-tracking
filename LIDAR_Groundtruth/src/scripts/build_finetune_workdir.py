"""Build a CustomDataset-compatible workdir for PV-RCNN++ fine-tuning on
boreas-objects-v1.

Layout:
    /raid/exi/ms3d_workdir/boreas_objects_finetune/
        sequences/
            clip_NN/
                lidar/<fid>.npy        # xyz-only point clouds
                clip_NN.pkl            # per-frame infos with annos
                lidar_odom.npy         # (N, 4, 4) T_world_lidar
        ImageSets/
            train.txt                  # 27 clip names
            val.txt                    # 6 names
            test.txt                   # 5 names

Reads clip split from /raid/exi/eval/boreas_objects_v1/finetune_pvrcnn/clip_split.json
Reads labels from /raid/exi/boreas-objects-v1/labels_detection/<fid>.txt
Reads poses from /raid/exi/boreas-objects-v1/applanix/lidar_poses.csv

Annos class mapping (Boreas -> 3-class for Waymo PV-RCNN++):
    Car -> Vehicle, Pedestrian -> Pedestrian, Cyclist -> Cyclist, Misc -> dropped.
"""
from __future__ import annotations

import csv
import json
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

BOREAS_ROOT = Path("/raid/exi/boreas-objects-v1")
SPLIT_PATH = Path("/raid/exi/eval/boreas_objects_v1/finetune_pvrcnn/clip_split.json")
OUT_ROOT = Path("/raid/exi/ms3d_workdir/boreas_objects_finetune")

CLASS_MAP = {"Car": "Vehicle", "Pedestrian": "Pedestrian", "Cyclist": "Cyclist"}


def load_poses_csv(path: Path) -> Dict[int, np.ndarray]:
    """Return dict[ROSTime_int] -> T_world_lidar 4x4."""
    out: Dict[int, np.ndarray] = {}
    with open(path) as f:
        r = csv.DictReader(f)
        for row in r:
            ts = int(row["ROSTime"])
            x, y, z = float(row["easting"]), float(row["northing"]), float(row["altitude"])
            roll, pitch, heading = float(row["roll"]), float(row["pitch"]), float(row["heading"])
            # T_world_lidar: R_z(heading) * R_y(pitch) * R_x(roll), then translation
            cr, sr = np.cos(roll), np.sin(roll)
            cp, sp = np.cos(pitch), np.sin(pitch)
            ch, sh = np.cos(heading), np.sin(heading)
            Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
            Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            Rz = np.array([[ch, -sh, 0], [sh, ch, 0], [0, 0, 1]])
            R = Rz @ Ry @ Rx
            T = np.eye(4, dtype=np.float32)
            T[:3, :3] = R
            T[:3, 3] = [x, y, z]
            out[ts] = T
    return out


def parse_label(label_path: Path) -> Tuple[np.ndarray, List[str]]:
    """Parse one Boreas label file. Returns (boxes (N,7), names (N,))."""
    boxes, names = [], []
    if not label_path.is_file():
        return np.zeros((0, 7), dtype=np.float32), names
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 10:
                continue
            # File order: uuid type l w h x y z yaw npts
            cls = parts[1]
            if cls not in CLASS_MAP:
                continue
            l, w, h = float(parts[2]), float(parts[3]), float(parts[4])
            x, y, z = float(parts[5]), float(parts[6]), float(parts[7])
            yaw = float(parts[8])
            # CustomDataset expects gt_boxes_lidar in [x, y, z, dx, dy, dz, yaw]
            # where dx=length-along-x-at-yaw=0, dy=width, dz=height. Boreas
            # matches that convention (lidar-frame yaw, length along x).
            boxes.append([x, y, z, l, w, h, yaw])
            names.append(CLASS_MAP[cls])
    if not boxes:
        return np.zeros((0, 7), dtype=np.float32), names
    return np.array(boxes, dtype=np.float32), names


def convert_lidar_bin_to_npy(src_bin: Path, dst_npy: Path) -> None:
    """Boreas .bin has 6 floats/point (x,y,z,intensity,laser_id,beam_id?).
    We keep only xyz for the CustomDataset multi-sweep stack."""
    pts = np.fromfile(str(src_bin), dtype=np.float32).reshape(-1, 6)
    np.save(str(dst_npy), pts[:, :3].astype(np.float32))


def build_clip_sequence(
    clip_name: str,
    frame_ids: List[str],
    poses: Dict[int, np.ndarray],
    seq_dir: Path,
) -> None:
    """Build sequences/<clip_name>/ with lidar/, pkl, odom."""
    lidar_dir = seq_dir / "lidar"
    lidar_dir.mkdir(parents=True, exist_ok=True)

    n = len(frame_ids)
    odom = np.zeros((n, 4, 4), dtype=np.float32)
    infos = []
    for j, fid in enumerate(frame_ids):
        # Convert lidar
        src_bin = BOREAS_ROOT / "lidar" / f"{fid}.bin"
        dst_npy = lidar_dir / f"{fid}.npy"
        if not dst_npy.is_file():
            convert_lidar_bin_to_npy(src_bin, dst_npy)

        # Look up pose
        ts = int(fid)
        if ts in poses:
            odom[j] = poses[ts]
        else:
            odom[j] = np.eye(4, dtype=np.float32)

        # Annos
        boxes, names = parse_label(BOREAS_ROOT / "labels_detection" / f"{fid}.txt")
        info = {
            "frame_id": fid,
            "timestamp": np.int64(ts),
            "point_cloud": {
                "lidar_sequence": clip_name,
                "sample_idx": j,
                "num_features": 3,
            },
            "lidar_path": str(dst_npy),
            "pose": odom[j],
            "annos": {
                "name": np.array(names, dtype=object),
                "gt_boxes_lidar": boxes,
            },
        }
        infos.append(info)

    np.save(str(seq_dir / "lidar_odom.npy"), odom)
    with open(seq_dir / f"{clip_name}.pkl", "wb") as f:
        pickle.dump(infos, f)


def main() -> None:
    with open(SPLIT_PATH) as f:
        split = json.load(f)
    poses = load_poses_csv(BOREAS_ROOT / "applanix" / "lidar_poses.csv")
    print(f"[prep] loaded {len(poses)} poses")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    seqs_root = OUT_ROOT / "sequences"
    seqs_root.mkdir(exist_ok=True)
    imgsets = OUT_ROOT / "ImageSets"
    imgsets.mkdir(exist_ok=True)

    # Build clips, naming them clip_<split>_<idx>
    splits_clips = {
        "train": split["train_clips"],
        "val":   split["val_clips"],
        "test":  split["test_clips"],
    }
    split_clip_names = {"train": [], "val": [], "test": []}

    total = sum(len(cs) for cs in splits_clips.values())
    progress = 0
    for split_name, clips in splits_clips.items():
        for idx, clip_fids in enumerate(clips):
            clip_name = f"clip_{split_name}_{idx:03d}"
            seq_dir = seqs_root / clip_name
            print(f"[prep] {progress+1}/{total} {clip_name}: {len(clip_fids)} frames")
            build_clip_sequence(clip_name, clip_fids, poses, seq_dir)
            split_clip_names[split_name].append(clip_name)
            progress += 1

    for split_name, names in split_clip_names.items():
        (imgsets / f"{split_name}.txt").write_text("\n".join(names) + "\n")
        print(f"[prep] wrote ImageSets/{split_name}.txt with {len(names)} clip names")

    print(f"[prep] DONE -> {OUT_ROOT}")


if __name__ == "__main__":
    sys.exit(main())
