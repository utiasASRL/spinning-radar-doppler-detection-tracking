"""Combine DetZero GRM+PRM refined boxes onto MS3D's box-frame structure.

Differences vs detzero_to_ms3d.py:
  - Does NOT add KF-propagated boxes — only refines boxes that existed in MS3D
  - Preserves MS3D's original score (instead of clamping to POS_TH=0.8 or 1.0)
  - Matches refined boxes to MS3D boxes by 3D position (NN within radius)

The CRM (Confidence Refine Model) was not run in our pipeline, so GRM/PRM
emit score=1.0 for every box. Using those scores destroys the AP curve.

Result: refined ps_dict same shape/count as MS3D's, with per-box geometry
and position refined where DetZero produced a match.
"""
from __future__ import annotations

import argparse
import copy
import pickle
from pathlib import Path
from typing import Dict, List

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
    match_radius: float = 1.0,
) -> None:
    grm = load_pkl(grm_pkl)
    prm = load_pkl(prm_pkl)
    orig = load_pkl(orig_pkl)
    seq_info = load_pkl(seq_pkl)

    sidx_to_fid = {entry["point_cloud"]["sample_idx"]: str(entry["frame_id"]) for entry in seq_info}

    grm = grm[next(iter(grm))]
    prm = prm[next(iter(prm))]

    # Build per-frame index of refined boxes:  fid -> list of (xy, full box7).
    refined_by_frame: Dict[str, List[tuple]] = {}
    for obj_id in set(prm.keys()) | set(grm.keys()):
        prm_obj = prm.get(obj_id)
        grm_obj = grm.get(obj_id)
        if prm_obj is None and grm_obj is None:
            continue
        # Walk PRM-frame list (which sets the position/yaw); GRM provides sizes.
        if prm_obj is not None:
            prm_boxes = prm_obj["boxes_lidar"]
            prm_frames = prm_obj["frame_id"]
            grm_by_frame = {}
            if grm_obj is not None:
                grm_by_frame = {int(f): np.asarray(b).reshape(-1)[:7]
                                for f, b in zip(grm_obj["frame_id"], grm_obj["boxes_lidar"])}
            for i, frm in enumerate(prm_frames):
                frm = int(frm)
                fid = sidx_to_fid.get(frm)
                if fid is None:
                    continue
                pb = np.asarray(prm_boxes[i]).reshape(-1)
                gb = grm_by_frame.get(frm, pb)
                box7 = np.array([pb[0], pb[1], pb[2], gb[3], gb[4], gb[5], pb[6]], dtype=np.float32)
                refined_by_frame.setdefault(fid, []).append((box7[0:2], box7))
        else:
            # GRM only (PRM missing): keep original position/yaw from GRM output
            for f, b in zip(grm_obj["frame_id"], grm_obj["boxes_lidar"]):
                frm = int(f)
                fid = sidx_to_fid.get(frm)
                if fid is None:
                    continue
                box7 = np.asarray(b).reshape(-1)[:7].astype(np.float32)
                refined_by_frame.setdefault(fid, []).append((box7[0:2], box7))

    # Walk original MS3D ps_dict, refine vehicle boxes in-place where matched.
    n_refined = n_unmatched = n_total = 0
    out_dict: Dict[str, dict] = {}
    for fid, ps in orig.items():
        new_entry = copy.deepcopy(ps)
        arr = np.asarray(new_entry["gt_boxes"], dtype=np.float32)
        if arr.shape[0] == 0:
            out_dict[fid] = new_entry
            continue
        veh_mask = np.abs(arr[:, 7]) == 1
        veh_idx = np.flatnonzero(veh_mask)
        n_total += int(veh_mask.sum())

        candidates = refined_by_frame.get(str(fid), [])
        if not candidates:
            out_dict[fid] = new_entry
            n_unmatched += int(veh_mask.sum())
            continue

        cand_xy = np.stack([c[0] for c in candidates], axis=0)  # (M, 2)
        cand_box = np.stack([c[1] for c in candidates], axis=0)  # (M, 7)
        used = np.zeros(cand_xy.shape[0], dtype=bool)

        for i in veh_idx:
            orig_xy = arr[i, :2]
            d = np.linalg.norm(cand_xy - orig_xy[None, :], axis=1)
            d[used] = np.inf
            j = int(np.argmin(d))
            if d[j] <= match_radius:
                # Replace position + size + yaw, keep original class/score.
                arr[i, :7] = cand_box[j]
                used[j] = True
                n_refined += 1
            else:
                n_unmatched += 1

        new_entry["gt_boxes"] = arr
        out_dict[fid] = new_entry

    save_pkl(out_dict, out_pkl)
    print(f"[detzero_to_ms3d_v2] refined {n_refined}/{n_total} vehicle boxes "
          f"(unmatched: {n_unmatched}); wrote {out_pkl}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--grm", type=Path, required=True)
    p.add_argument("--prm", type=Path, required=True)
    p.add_argument("--orig", type=Path, required=True, help="Original MS3D final_ps_dict.pkl")
    p.add_argument("--seq-pkl", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--match-radius", type=float, default=1.0)
    args = p.parse_args()
    combine_refined(args.grm, args.prm, args.orig, args.seq_pkl, args.out,
                    match_radius=args.match_radius)


if __name__ == "__main__":
    main()
