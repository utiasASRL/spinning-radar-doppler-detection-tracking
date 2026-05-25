"""A/B ablation of classical refiner components on the two top models.

For each base model (uses the *_tracked.pkl already produced by
test_classical_refiner.py — no need to re-run the tracker), apply:
  - size only        (track-median (l,w,h))
  - yaw only         (unwrap + median-filter)
  - xyz only         (conservative spline, s=0.02*N)
  - all (xyz+size+yaw)  (conservative)

Each variant scored against Boreas-objects-v1 GT.
"""
from __future__ import annotations

import copy
import csv
import pickle
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np

sys.path.insert(0, "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/src")

from lidar_gt.evaluate import pred_adapters, runner
from lidar_gt.postprocess.classical_track_refiner import refine_tracked_preds

GT_ROOT = "/raid/exi/boreas-objects-v1"
DEBUG_DIR = Path("/raid/exi/eval/boreas_objects_v1/_debug")
OUT_DIR = Path("/raid/exi/eval/boreas_objects_v1/results/phase6_classical_refiner")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLS_TO_ID = {"Car": 1, "Pedestrian": 2, "Cyclist": 3}


def preds_to_ms3d_pkl(preds, out_path):
    out = {}
    for fid, entry in preds.items():
        n = entry["boxes"].shape[0]
        if n == 0:
            out[fid] = {
                "gt_boxes": np.zeros((0, 9), dtype=np.float32),
                "num_pts": np.zeros(0, dtype=np.int64),
                "memory_counter": np.zeros(0, dtype=np.int64),
                "track_ids": np.zeros(0, dtype=np.int64),
            }
            continue
        arr = np.zeros((n, 9), dtype=np.float32)
        arr[:, :7] = entry["boxes"]
        arr[:, 2] += 2.0  # re-apply SHIFT_COOR so ms3d_pkl adapter subtracts it back
        arr[:, 7] = [CLS_TO_ID.get(c, 0) for c in entry["classes"]]
        arr[:, 8] = entry["scores"]
        out[fid] = {
            "gt_boxes": arr,
            "num_pts": np.zeros(n, dtype=np.int64),
            "memory_counter": np.zeros(n, dtype=np.int64),
            "track_ids": entry["track_ids"].astype(np.int64),
        }
    with open(out_path, "wb") as f:
        pickle.dump(out, f)


def score(name, pkl_path):
    t0 = time.time()
    r = runner.evaluate_run(
        gt_root=GT_ROOT,
        pred_format="ms3d_pkl", pred_path=str(pkl_path),
        pred_kwargs={"shift_z": 2.0},
        classes=("Car",),
        apply_tracker=None,
        tracking_min_pred_score=0.5,
        min_pred_score=0.0,
        model_name=name,
    )
    cls = "Car"
    det = r["detection"].get(cls, {})
    trk = r["tracking"].get(cls, {})
    iou = det.get("iou", {})
    rng = (det.get("range_ap_iou", {}) or {}).get("0.50", {}) or {}
    raw = det.get("raw_iou_0.5", {}) or {}
    print(f"   {name} done in {time.time()-t0:.1f}s", flush=True)
    return {
        "model": name,
        "AP@0.25": (iou.get("0.25") or {}).get("ap"),
        "AP@0.50": (iou.get("0.50") or {}).get("ap"),
        "AP@0.70": (iou.get("0.70") or {}).get("ap"),
        "mAP_dist": det.get("mAP_dist"),
        "AP_0-30m":  (rng.get("0.0-30.0m") or {}).get("ap"),
        "AP_30-50m": (rng.get("30.0-50.0m") or {}).get("ap"),
        "AP_50-75m": (rng.get("50.0-75.0m") or {}).get("ap"),
        "TP": raw.get("tp"), "FP": raw.get("fp"), "FN": raw.get("fn"),
        "Prec": raw.get("precision"), "Recall": raw.get("recall"),
        "MOTA": trk.get("MOTA"), "MOTP": trk.get("MOTP"),
        "IDF1": trk.get("IDF1"),
        "IDsw": trk.get("ID_switches"), "Frag": trk.get("Fragmentations"),
        "MT": trk.get("mostly_tracked"), "PT": trk.get("partially_tracked"),
        "ML": trk.get("mostly_lost"),
        "trk_R@50": trk.get("track_recall_50"),
        "coverage": r.get("frame_coverage"),
    }


def load_tracked(base_name):
    p = DEBUG_DIR / f"{base_name}_tracked.pkl"
    return pred_adapters.load("ms3d_pkl", str(p))


VARIANTS = [
    ("size",    dict(do_xyz=False, do_size=True,  do_yaw=False)),
    ("yaw",     dict(do_xyz=False, do_size=False, do_yaw=True)),
    ("xyz",     dict(do_xyz=True,  do_size=False, do_yaw=False)),
    ("all",     dict(do_xyz=True,  do_size=True,  do_yaw=True)),
]

BASES = [
    "ms3d_plus_sweep_winner",
    "pvrcnn_pp_anchor_s4_sweep_params",
]


def main():
    rows = []
    for base in BASES:
        print(f"\n[ablate] {base}: loading tracked preds", flush=True)
        tracked = load_tracked(base)
        for v_name, kwargs in VARIANTS:
            print(f"[ablate] {base}: variant={v_name}", flush=True)
            refined = refine_tracked_preds(tracked, classes=("Car",),
                                           smoothing=0.02, **kwargs)
            pkl = DEBUG_DIR / f"{base}_ablate_{v_name}.pkl"
            preds_to_ms3d_pkl(refined, pkl)
            rows.append(score(f"{base}+{v_name}", pkl))

    # Append to phase6 results.csv so they show up in the combined leaderboard
    out_csv = OUT_DIR / "results.csv"
    cols = list(rows[0].keys())
    # Preserve existing rows
    existing_rows = []
    if out_csv.exists():
        with open(out_csv) as f:
            r = csv.DictReader(f)
            existing_rows = list(r)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in existing_rows:
            w.writerow([r.get(c, "") for c in cols])
        for r in rows:
            w.writerow([r[c] for c in cols])
    print(f"\n[ablate] wrote {out_csv}\n", flush=True)

    # Comparison table
    print(f"{'model':<60} {'AP@0.5':>8} {'AP@0.7':>8} {'MOTA':>8} {'IDF1':>8} {'IDsw':>6} {'FP':>6}", flush=True)
    for r in existing_rows + [{k: str(v) for k, v in row.items()} for row in rows]:
        try:
            print(f"{r['model']:<60} {float(r['AP@0.50']):>8.3f} {float(r['AP@0.70']):>8.3f} "
                  f"{float(r['MOTA']):>8.3f} {float(r['IDF1']):>8.3f} "
                  f"{int(float(r['IDsw'])):>6d} {int(float(r['FP'])):>6d}", flush=True)
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
