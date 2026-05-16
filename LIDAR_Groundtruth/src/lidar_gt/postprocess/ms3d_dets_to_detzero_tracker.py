"""Convert MS3D's ensemble-fused per-frame detections (initial_pseudo_labels.pkl)
into DetZero tracker's input format: a list of per-frame dicts.

DetZero tracker (WaymoTrackDataset) expects either a list or dict; with a list,
each entry is:
  {
    'sequence_name': str,
    'sample_idx': int,           # or 'frame_id'
    'frame_id': int,
    'pose':       (4, 4) float   # T_world_lidar
    'boxes_lidar': (N, 7) float  # [x,y,z,dx,dy,dz,yaw]  in LIDAR frame (NOT shifted)
    'score':      (N,)  float
    'name':       (N,) object    # class names: 'Vehicle' / 'Pedestrian' / 'Cyclist'
  }

MS3D side:
  initial_pseudo_labels.pkl is a dict {frame_id_str: {'gt_boxes': (N, 9)}}
  where col 7 = class_id (1=Veh, 2=Ped, 3=Cyc) and col 8 = score.
  Boxes are in MS3D's "lidar + SHIFT_COOR z" frame; we undo the shift here
  so DetZero gets boxes in true-lidar frame matching `pose`.

Note: per-row class_id semantics in MS3D are signed (negative = "training-mask
off" for that box). For tracking purposes we treat negatives as positives —
the tracker should still associate them; the refiner / final filter handles
quality.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np


CLASS_NAMES = {1: "Vehicle", 2: "Pedestrian", 3: "Cyclist"}


def load_boreas_seq(seq_dir: Path):
    """Return (fid_to_info, seq_name).

    fid_to_info[fid] = {'sample_idx', 'pose', 'lidar_path'}
    """
    seq_pkl = next(seq_dir.glob("*.pkl"))
    odom = seq_dir / "lidar_odom.npy"
    poses = np.load(str(odom))
    with open(seq_pkl, "rb") as f:
        seq_info = pickle.load(f)
    fid_to_info: Dict[str, dict] = {}
    for entry in seq_info:
        fid_to_info[str(entry["frame_id"])] = {
            "sample_idx": int(entry["point_cloud"]["sample_idx"]),
            "pose": poses[entry["point_cloud"]["sample_idx"]].astype(np.float32),
            "lidar_path": entry["lidar_path"],
        }
    return fid_to_info, seq_dir.name


def build_tracker_inputs(
    initial_ps_pkl: Path,
    seq_dir: Path,
    out_pkl: Path,
    *,
    shift_coor_z: float = 2.0,
    score_floor: float = 0.0,
) -> None:
    fid_to_info, seq_name = load_boreas_seq(seq_dir)
    with open(initial_ps_pkl, "rb") as f:
        ps_dict = pickle.load(f)

    out_list: List[dict] = []
    n_total_boxes = 0
    for fid_str, entry in ps_dict.items():
        info = fid_to_info.get(str(fid_str))
        if info is None:
            continue
        arr = entry["gt_boxes"] if isinstance(entry, dict) else entry
        arr = np.asarray(arr, dtype=np.float32)
        if arr.size == 0:
            boxes = np.zeros((0, 7), dtype=np.float32)
            scores = np.zeros((0,), dtype=np.float32)
            names = np.empty((0,), dtype=object)
        else:
            boxes = arr[:, :7].copy()
            # Undo SHIFT_COOR so boxes are in true-lidar frame matching `pose`.
            boxes[:, 2] -= shift_coor_z
            class_ids = np.abs(arr[:, 7]).astype(int)
            scores = arr[:, 8].astype(np.float32)
            # Optional score filter
            if score_floor > 0:
                m = scores >= score_floor
                boxes = boxes[m]
                scores = scores[m]
                class_ids = class_ids[m]
            names = np.array(
                [CLASS_NAMES.get(int(c), "Vehicle") for c in class_ids],
                dtype=object,
            )
        n_total_boxes += int(boxes.shape[0])

        # NOTE: only include `frame_id` (which the tracker's ignore_key_list
        # treats as a scalar). `sample_idx` is NOT in that list and would be
        # subscripted by data_processor.overlap_box_filter -> TypeError on int.
        out_list.append({
            "sequence_name": seq_name,
            "frame_id": info["sample_idx"],
            "pose": info["pose"],
            "boxes_lidar": boxes.astype(np.float32),
            "score": scores.astype(np.float32),
            "name": names,
        })

    # Sort by frame_id so per-seq dict iteration is consistent
    out_list.sort(key=lambda d: d["frame_id"])

    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_pkl, "wb") as f:
        pickle.dump(out_list, f)
    print(f"[ms3d_dets_to_detzero_tracker] wrote {out_pkl}")
    print(f"  frames: {len(out_list)}, total boxes: {n_total_boxes}, seq: {seq_name}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--initial-ps", type=Path, required=True,
                   help="MS3D initial_pseudo_labels.pkl path")
    p.add_argument("--seq-dir", type=Path, required=True,
                   help="Boreas workdir sequence dir (with seq.pkl + lidar_odom.npy)")
    p.add_argument("--out", type=Path, required=True,
                   help="Output detection-results pkl (DetZero tracker input)")
    p.add_argument("--shift-coor-z", type=float, default=2.0,
                   help="MS3D SHIFT_COOR z offset to undo")
    p.add_argument("--score-floor", type=float, default=0.0,
                   help="Drop detections below this score (0 = keep all)")
    args = p.parse_args()
    build_tracker_inputs(
        args.initial_ps, args.seq_dir, args.out,
        shift_coor_z=args.shift_coor_z, score_floor=args.score_floor,
    )


if __name__ == "__main__":
    main()
