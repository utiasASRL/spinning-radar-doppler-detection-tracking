"""Score 4 PV-RCNN++-ensemble entries:
  - pvrcnn_321 + sweep_tracker          (3:2:1 weights, sweep winner tracker, no refiner)
  - pvrcnn_321 + sweep_tracker + xyz_refiner
  - pvrcnn_111 + sweep_tracker          (1:1:1 weights = reuse ms3d_v1_pvrcnn_lyft_nus pkl)
  - pvrcnn_111 + sweep_tracker + xyz_refiner

Writes results to phase2_ms3d_fusions/results.csv (appended).
"""
from __future__ import annotations

import csv
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/src")

from lidar_gt.evaluate import pred_adapters, post_track, runner
from lidar_gt.postprocess.classical_track_refiner import refine_tracked_preds

GT_ROOT = "/raid/exi/boreas-objects-v1"
PHASE2_DIR = Path("/raid/exi/eval/boreas_objects_v1/results/phase2_ms3d_fusions")
DEBUG_DIR = Path("/raid/exi/eval/boreas_objects_v1/_debug")

PKLS = {
    # Sibling of ms3d_plus_baseline (VoxelRCNN 3:2:1) — swaps Waymo VoxelRCNN -> Waymo PV-RCNN++
    "ms3d_pvrcnnW_voxL_voxN_w321":
      "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/tools/cfgs/target_custom/label_generation/round1_objects/ms3d_v3_pvrcnn_lyft_nus_321/ps_labels/final_ps_dict.pkl",
    # Equal-weight variant (1:1:1) — same arch mix
    "ms3d_pvrcnnW_voxL_voxN_w111":
      "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/tools/cfgs/target_custom/label_generation/round1_objects/ms3d_v1_pvrcnn_lyft_nus/ps_labels/final_ps_dict.pkl",
}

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
        arr[:, 2] += 2.0  # re-apply SHIFT_COOR for ms3d_pkl adapter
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
    print(f"   {name} done in {time.time()-t0:.1f}s  MOTA={trk.get('MOTA'):.3f} "
          f"IDF1={trk.get('IDF1'):.3f} AP@0.5={iou.get('0.50',{}).get('ap'):.3f}",
          flush=True)
    return {
        "phase": "phase2_ms3d_fusions",
        "model": name, "video": "", "group": "ms3d-pvrcnn-fusion",
        "tracker": "simpletrack-sweep",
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


def build_and_score(tag, src_pkl):
    """Apply sweep tracker, then optionally xyz-refiner; save + score both."""
    print(f"\n[{tag}] loading + tracking", flush=True)
    preds = pred_adapters.load("ms3d_pkl", src_pkl, shift_z=2.0)
    tracked = post_track.apply_simpletrack(
        preds, gt_root=GT_ROOT, classes=("Car",),
        min_birth_score=0.7, dist_threshold=4.0,
        override_existing=True,
    )
    p_no_refine = DEBUG_DIR / f"{tag}_tracked.pkl"
    preds_to_ms3d_pkl(tracked, p_no_refine)
    row_a = score(f"{tag}+sweep", p_no_refine)

    print(f"[{tag}] applying xyz-refiner", flush=True)
    refined = refine_tracked_preds(tracked, classes=("Car",), smoothing=0.02,
                                   do_xyz=True, do_size=False, do_yaw=False)
    p_refined = DEBUG_DIR / f"{tag}_refined.pkl"
    preds_to_ms3d_pkl(refined, p_refined)
    row_b = score(f"{tag}+sweep+xyz_refiner", p_refined)
    return row_a, row_b


def main():
    rows = []
    for tag, src in PKLS.items():
        if not Path(src).is_file():
            print(f"[skip] {tag}: pkl missing at {src}", flush=True)
            continue
        a, b = build_and_score(tag, src)
        rows.extend([a, b])

    # Append to phase2 csv (preserve existing rows)
    out_csv = PHASE2_DIR / "results.csv"
    existing = []
    cols = list(rows[0].keys())
    if out_csv.exists():
        with open(out_csv) as f:
            r = csv.DictReader(f)
            existing = list(r)
            # Normalize cols across runs
            for c in cols:
                for er in existing:
                    er.setdefault(c, "")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for er in existing:
            w.writerow([er.get(c, "") for c in cols])
        for r in rows:
            w.writerow([r[c] for c in cols])
    print(f"\n[score] appended {len(rows)} rows to {out_csv}", flush=True)

    # Headline comparison
    print(f"\n{'model':<55} {'AP@0.5':>8} {'AP@0.7':>8} {'MOTA':>8} {'IDF1':>8} {'IDsw':>6} {'FP':>6}", flush=True)
    for r in rows:
        print(f"{r['model']:<55} {r['AP@0.50']:>8.3f} {r['AP@0.70']:>8.3f} "
              f"{r['MOTA']:>8.3f} {r['IDF1']:>8.3f} "
              f"{int(r['IDsw']):>6d} {int(r['FP']):>6d}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
