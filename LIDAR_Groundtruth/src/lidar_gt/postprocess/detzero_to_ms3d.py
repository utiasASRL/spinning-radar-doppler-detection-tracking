"""Convert DetZero refined output back into MS3D's final_ps_dict.pkl schema.

Inputs:
  - GRM pkl  (refined sizes)
  - PRM pkl  (refined positions + yaw)
  - original final_ps_dict.pkl (for the per-frame schema + non-vehicle boxes)
  - Boreas seq pkl (sample_idx ↔ frame_id mapping)

Output:
  - final_ps_dict_refined.pkl  with the same {frame_id: {'gt_boxes', 'num_pts',
    'memory_counter'}} schema as MS3D, but vehicle boxes replaced by DetZero-
    refined ones. Pedestrians and other classes are passed through from the
    original pkl.

Combination rule per (obj_id, frame_id):
  center (x, y, z) ← PRM
  yaw              ← PRM
  size  (dx, dy, dz) ← GRM
  score            ← PRM score (matches MS3D's POS_TH clamping)
  class_id         ← 1 (Vehicle)

Boxes are in MS3D's "lidar+shift" frame already (DetZero's revert_to_each_frame
applied inv(pose) to the world-frame refined box; we provided pose as
T_world_lidar so output is in lidar frame; SHIFT_COOR z stays baked in).
"""
from __future__ import annotations

import argparse
import copy
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def load_pkl(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_pkl(obj, path: Path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def combine_refined(
    grm_pkl: Path,
    prm_pkl: Path,
    orig_pkl: Path,
    seq_pkl: Path,
    out_pkl: Path,
    *,
    pos_th_veh: float = 0.8,
    drop_vehicle_orig: bool = True,
) -> None:
    grm = load_pkl(grm_pkl)
    prm = load_pkl(prm_pkl)
    orig = load_pkl(orig_pkl)
    seq_info = load_pkl(seq_pkl)

    # Build sample_idx -> frame_id_str mapping
    sidx_to_fid = {entry["point_cloud"]["sample_idx"]: str(entry["frame_id"]) for entry in seq_info}

    # The GRM/PRM pkls are keyed by seq_name -> {obj_id: {...}}. We only have one
    # sequence here.
    assert len(grm) == 1 and len(prm) == 1, "expected single-sequence pkls"
    seq_name_grm = next(iter(grm))
    seq_name_prm = next(iter(prm))
    assert seq_name_grm == seq_name_prm, f"seq mismatch: GRM={seq_name_grm} PRM={seq_name_prm}"
    grm = grm[seq_name_grm]
    prm = prm[seq_name_prm]

    # Per-frame list of refined vehicle boxes
    per_frame_boxes: Dict[str, List[Tuple[np.ndarray, float, int]]] = {}  # fid -> [(box7, score, sticky_id), ...]

    # Sticky-ID remapping: DetZero/MS3D's raw obj_ids are large/namespaced numbers
    # (veh_all <1M, veh_static 1M..2M, ped 2M..3M). For display we want simple
    # sequential IDs 1, 2, 3, ... assigned in a stable order (sorted by raw id).
    sticky_id_map: Dict[int, int] = {raw: i + 1 for i, raw in enumerate(sorted(prm.keys()))}

    n_objs_refined = 0
    n_box_refined = 0
    for obj_id, prm_obj in prm.items():
        grm_obj = grm.get(obj_id)
        if grm_obj is None:
            continue
        sticky_id = sticky_id_map[obj_id]
        n_objs_refined += 1
        # GRM boxes are list of (1, 7) arrays; PRM boxes are list of (7,) arrays
        grm_boxes = grm_obj["boxes_lidar"]
        prm_boxes = prm_obj["boxes_lidar"]
        prm_frames = prm_obj["frame_id"]
        grm_frames = grm_obj["frame_id"]
        prm_scores = prm_obj.get("score", [1.0] * len(prm_frames))
        # Build a frame->grm_box lookup (in case ordering differs)
        grm_by_frame = {int(f): np.asarray(b).reshape(-1)[:7] for f, b in zip(grm_frames, grm_boxes)}
        for i, frm_int in enumerate(prm_frames):
            frm_int = int(frm_int)
            prm_b = np.asarray(prm_boxes[i]).reshape(-1)
            grm_b = grm_by_frame.get(frm_int)
            if grm_b is None:
                grm_b = prm_b
            # Combine: position+yaw from PRM, sizes from GRM
            box7 = np.array([
                prm_b[0], prm_b[1], prm_b[2],
                grm_b[3], grm_b[4], grm_b[5],
                prm_b[6],
            ], dtype=np.float32)
            score = float(prm_scores[i]) if i < len(prm_scores) else pos_th_veh
            score = max(score, pos_th_veh)  # clamp up like MS3D's update_ps does
            fid = sidx_to_fid.get(frm_int)
            if fid is None:
                continue
            per_frame_boxes.setdefault(fid, []).append((box7, score, sticky_id))
            n_box_refined += 1

    print(f"[detzero_to_ms3d] refined: {n_objs_refined} objects, {n_box_refined} box-frames")

    # Build new final_ps_dict
    out_dict: Dict[str, dict] = {}
    for fid, ps in orig.items():
        new_entry = copy.deepcopy(ps)
        orig_arr = np.asarray(new_entry["gt_boxes"], dtype=np.float32)
        if drop_vehicle_orig and orig_arr.shape[0] > 0:
            non_veh_mask = np.abs(orig_arr[:, 7]) != 1
            kept = orig_arr[non_veh_mask]
        else:
            kept = orig_arr

        # Append refined vehicle boxes. Also build a per-frame track_ids list
        # so the renderer can read IDs directly and skip the xy-NN bridge.
        refined = per_frame_boxes.get(str(fid), [])
        # IDs for non-vehicle pass-through boxes: keep them as 0 (the renderer
        # will treat 0 as "no sticky ID" and fall back to xy-NN for those).
        kept_n = kept.shape[0]
        track_ids_list: List[int] = [0] * kept_n
        if refined:
            refined_arr = np.zeros((len(refined), 9), dtype=np.float32)
            for i, (box7, score, sticky_id) in enumerate(refined):
                refined_arr[i, :7] = box7
                refined_arr[i, 7] = 1  # cls_id = Vehicle
                refined_arr[i, 8] = score
                track_ids_list.append(sticky_id)
            combined = np.vstack([kept, refined_arr]) if kept.size > 0 else refined_arr
        else:
            combined = kept

        new_entry["gt_boxes"] = combined.astype(np.float32)
        # num_pts / memory_counter: lengths must match; fill with zeros for new
        n = combined.shape[0]
        new_entry["num_pts"] = np.zeros(n, dtype=np.int64)
        new_entry["memory_counter"] = np.zeros(n, dtype=np.int64)
        new_entry["track_ids"] = np.array(track_ids_list, dtype=np.int64)
        out_dict[fid] = new_entry

    save_pkl(out_dict, out_pkl)
    print(f"[detzero_to_ms3d] wrote {out_pkl}  ({sum(v['gt_boxes'].shape[0] for v in out_dict.values())} total boxes)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--grm", type=Path, required=True, help="Vehicle GRM output pkl")
    p.add_argument("--prm", type=Path, required=True, help="Vehicle PRM output pkl")
    p.add_argument("--orig", type=Path, required=True, help="Original MS3D final_ps_dict.pkl")
    p.add_argument("--seq-pkl", type=Path, required=True, help="Boreas seq pkl (sample_idx <-> frame_id)")
    p.add_argument("--out", type=Path, required=True, help="Output refined final_ps_dict.pkl")
    p.add_argument("--pos-th-veh", type=float, default=0.8, help="POS_TH for vehicle score clamp")
    p.add_argument("--keep-vehicle-orig", action="store_true",
                   help="Don't drop original vehicle boxes; keep both refined + original")
    args = p.parse_args()
    combine_refined(
        args.grm, args.prm, args.orig, args.seq_pkl, args.out,
        pos_th_veh=args.pos_th_veh,
        drop_vehicle_orig=not args.keep_vehicle_orig,
    )


if __name__ == "__main__":
    main()
