"""Classical (non-learned) offline track refiner.

Operates on tracked predictions (per-frame boxes + track_ids). For each track:
  - Smooth (x, y, z) over time via cubic spline (s ∝ track length)
  - Replace per-frame size (dx, dy, dz) with the track-wide median
    (cars don't change size; this kills jitter)
  - Unwrap yaw, apply median filter, re-wrap

Mathematically a SMOOTHING operation: never adds/removes boxes, never moves a
box outside the neighborhood of its original position. Bounded worst case.

Input/output schema matches lidar_gt.evaluate.pred_adapters: dict
  {frame_id_str: {'boxes': (N,7), 'scores': (N,), 'classes': (N,) obj,
                  'track_ids': (N,) int64}}
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List

import numpy as np


def _smooth_xyz_spline(times: np.ndarray, xyz: np.ndarray,
                       smoothing: float = 0.02) -> np.ndarray:
    """Cubic-spline-smooth (N, 3). s = smoothing * N (units: m²·N).

    smoothing tied to detector noise variance, NOT trajectory variance.
    Default 0.02 ~ allows RMS residual ~sqrt(0.02) = 0.14m per point.
    """
    from scipy.interpolate import UnivariateSpline
    n = len(times)
    if n < 4:
        return xyz
    order = np.argsort(times)
    t = times[order].astype(np.float64)
    x = xyz[order]
    keep = np.concatenate([[True], np.diff(t) > 0])
    t = t[keep]
    x = x[keep]
    if t.shape[0] < 4:
        return xyz
    out = np.zeros_like(x)
    s = smoothing * len(t)
    for d in range(3):
        try:
            spl = UnivariateSpline(t, x[:, d], k=3, s=s)
            out[:, d] = spl(t)
        except Exception:
            out[:, d] = x[:, d]
    inv = np.argsort(order[keep])
    return out[inv]


def _smooth_yaw(yaws: np.ndarray) -> np.ndarray:
    if len(yaws) < 3:
        return yaws
    from scipy.signal import medfilt
    unwrapped = np.unwrap(yaws)
    k = min(5, len(unwrapped) | 1)  # nearest odd <= 5
    if k < 3:
        return yaws
    smoothed = medfilt(unwrapped, kernel_size=k)
    return ((smoothed + np.pi) % (2 * np.pi)) - np.pi


def _median_size(sizes: np.ndarray) -> np.ndarray:
    if sizes.shape[0] < 2:
        return sizes
    med = np.median(sizes, axis=0)
    return np.tile(med[None, :], (sizes.shape[0], 1))


def refine_tracked_preds(
    preds: Dict[str, dict],
    *,
    classes: Iterable[str] = ("Car",),
    smoothing: float = 0.02,
    do_xyz: bool = True,
    do_size: bool = True,
    do_yaw: bool = True,
) -> Dict[str, dict]:
    """Return a new preds dict with smoothed boxes per track.

    smoothing: scipy UnivariateSpline `s` factor. Final s = smoothing * N
    (where N = track length). Conservative default 0.02 ~ 0.14m RMS per point.

    do_xyz/do_size/do_yaw: enable each smoothing component independently
    (for ablation testing).

    Boxes whose track_id is -1 (untracked) pass through unchanged.
    """
    out: Dict[str, dict] = {fid: {
        "boxes": v["boxes"].copy(),
        "scores": v["scores"].copy(),
        "classes": v["classes"].copy(),
        "track_ids": v["track_ids"].copy(),
    } for fid, v in preds.items()}

    classes = set(classes)
    # Index per (track_id, class) -> list of (fid, box_idx_in_frame)
    by_tid: Dict[tuple, List] = defaultdict(list)
    for fid in sorted(preds.keys(), key=lambda s: int(s) if s.isdigit() else hash(s)):
        entry = out[fid]
        for i in range(entry["boxes"].shape[0]):
            tid = int(entry["track_ids"][i])
            cls = entry["classes"][i]
            if tid < 0 or cls not in classes:
                continue
            by_tid[(tid, cls)].append((fid, i))

    refined_count = 0
    for (tid, cls), occ in by_tid.items():
        if len(occ) < 2:
            continue  # nothing to smooth
        times = np.array([int(fid) for fid, _ in occ], dtype=np.float64)
        # Normalize times: microsecond timestamps -> seconds (numerical stability)
        times = (times - times.min()) / 1e6
        boxes = np.stack([out[fid]["boxes"][i] for fid, i in occ], axis=0)
        xyz = boxes[:, 0:3]
        sizes = boxes[:, 3:6]
        yaws = boxes[:, 6]

        xyz_s = _smooth_xyz_spline(times, xyz, smoothing=smoothing) if do_xyz else xyz
        sizes_s = _median_size(sizes) if do_size else sizes
        yaws_s = _smooth_yaw(yaws) if do_yaw else yaws

        for k, (fid, i) in enumerate(occ):
            new_box = out[fid]["boxes"][i].copy()
            new_box[0:3] = xyz_s[k]
            new_box[3:6] = sizes_s[k]
            new_box[6] = yaws_s[k]
            out[fid]["boxes"][i] = new_box
        refined_count += 1

    print(f"[classical_refiner] refined {refined_count} tracks "
          f"({sum(len(v) for v in by_tid.values())} box-frames)")
    return out


if __name__ == "__main__":
    import argparse, pickle, sys
    p = argparse.ArgumentParser()
    p.add_argument("--in-pkl", required=True, help="ms3d-format pkl (final_ps_dict)")
    p.add_argument("--out-pkl", required=True)
    p.add_argument("--smoothing", type=float, default=0.3)
    args = p.parse_args()

    # Quick demo: load ms3d_pkl, refine, write back in same format.
    from lidar_gt.evaluate.pred_adapters import ms3d_pkl
    preds = ms3d_pkl.load(args.in_pkl)
    refined = refine_tracked_preds(preds, classes=("Car",), smoothing=args.smoothing)

    # Rewrite into ms3d_pkl format: each frame -> {'gt_boxes': (N,9), ...}
    out_dict = {}
    with open(args.in_pkl, "rb") as f:
        orig = pickle.load(f)
    for fid, entry in orig.items():
        arr = np.asarray(entry.get("gt_boxes", np.zeros((0, 9))), dtype=np.float32).copy()
        if arr.size == 0 or arr.shape[0] == 0:
            out_dict[fid] = entry
            continue
        # Build map old (cls_signed, pos) -> refined box if Car
        ref_entry = refined.get(str(fid))
        if ref_entry is None:
            out_dict[fid] = entry
            continue
        veh_idx = np.where(np.abs(arr[:, 7]) == 1)[0]
        if len(veh_idx) and len(ref_entry["boxes"]) == arr.shape[0]:
            # When adapter preserved order, just use indices
            for j, vidx in enumerate(veh_idx):
                # Find matching refined box at this position
                # (adapter preserves order, so position is same)
                arr[vidx, 0:7] = ref_entry["boxes"][vidx, :7]
                arr[vidx, 2] += 2.0  # re-apply SHIFT_COOR for ms3d_pkl storage
        entry = dict(entry)
        entry["gt_boxes"] = arr
        out_dict[fid] = entry

    with open(args.out_pkl, "wb") as f:
        pickle.dump(out_dict, f)
    print(f"wrote {args.out_pkl}")
