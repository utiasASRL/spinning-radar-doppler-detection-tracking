"""End-to-end test of classical_track_refiner against the top two pipelines.

For each base model:
  1. Load predictions
  2. Apply SimpleTrack with sweep-winner params (birth=0.7, dist=4.0)
  3. Apply classical refiner
  4. Write as ms3d_pkl format
  5. Score via the eval harness (Car only, tracking_min_pred_score=0.5)

Outputs results.csv to phase6_classical_refiner/ in the eval results tree
and a side-by-side comparison printed to stdout.
"""
from __future__ import annotations

import csv
import pickle
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np

sys.path.insert(0, "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/src")

from lidar_gt.evaluate import pred_adapters, post_track, runner
from lidar_gt.postprocess.classical_track_refiner import refine_tracked_preds

GT_ROOT = "/raid/exi/boreas-objects-v1"
OUT_DIR = Path("/raid/exi/eval/boreas_objects_v1/results/phase6_classical_refiner")
PKL_OUT_DIR = Path("/raid/exi/eval/boreas_objects_v1/_debug")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PKL_OUT_DIR.mkdir(parents=True, exist_ok=True)


def preds_to_ms3d_pkl(preds: Dict[str, dict], out_path: Path) -> None:
    """Write our common-schema preds dict into ms3d_pkl format for scoring."""
    CLS_TO_ID = {"Car": 1, "Pedestrian": 2, "Cyclist": 3}
    out: Dict[str, dict] = {}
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
        # Re-apply SHIFT_COOR (+2 to z) so the adapter's subtraction lands us back.
        arr[:, 2] += 2.0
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
    print(f"  wrote {out_path}", flush=True)


def build_refined_pkl(base_name: str, pred_format: str, pred_path: str,
                      pred_kwargs: dict) -> tuple[Path, Path]:
    """Apply tracker -> classical refiner; save both before/after pkls."""
    print(f"\n[refiner-test] {base_name}: load preds", flush=True)
    preds = pred_adapters.load(pred_format, pred_path, **pred_kwargs)
    print(f"  applying SimpleTrack (birth=0.7 dist=4.0)...", flush=True)
    tracked = post_track.apply_simpletrack(
        preds, gt_root=GT_ROOT, classes=("Car",),
        min_birth_score=0.7, dist_threshold=4.0,
        override_existing=True,
    )
    pre_path = PKL_OUT_DIR / f"{base_name}_tracked.pkl"
    preds_to_ms3d_pkl(tracked, pre_path)

    print(f"  applying classical_refiner (spline xyz + median size + smoothed yaw)...",
          flush=True)
    refined = refine_tracked_preds(tracked, classes=("Car",), smoothing=0.3)
    post_path = PKL_OUT_DIR / f"{base_name}_refined.pkl"
    preds_to_ms3d_pkl(refined, post_path)

    return pre_path, post_path


def score(name: str, pkl_path: Path) -> dict:
    t0 = time.time()
    r = runner.evaluate_run(
        gt_root=GT_ROOT,
        pred_format="ms3d_pkl", pred_path=str(pkl_path),
        pred_kwargs={"shift_z": 2.0},
        classes=("Car",),
        # No post-hoc tracker — tracks are already baked into the pkl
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


MODELS = [
    ("ms3d_plus_sweep_winner",
     "ms3d_pkl",
     "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/tools/cfgs/target_custom/label_generation/round1_objects/ms3d_plus/ps_labels/final_ps_dict.pkl",
     {"shift_z": 2.0}),
    ("pvrcnn_pp_anchor_s4_sweep_params",
     "openpcdet_pkl",
     "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/output/model_zoo/waymo_pretrained/cfgs/waymo_pv_rcnn_plusplus_resnet_anchorhead_4f_xyzt_allcls/default/eval/epoch_4/val/waymopv4xyzt_custom4xyzt_notta_objects/result.pkl",
     {"shift_z": 2.0}),
]


def main() -> int:
    rows = []
    for base_name, fmt, path, kw in MODELS:
        pre_path, post_path = build_refined_pkl(base_name, fmt, path, kw)
        rows.append(score(f"{base_name}+sweep_track_only", pre_path))
        rows.append(score(f"{base_name}+sweep_track+classical_refiner", post_path))

    out_csv = OUT_DIR / "results.csv"
    cols = list(rows[0].keys())
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r[c] for c in cols])
    print(f"\n[refiner-test] wrote {out_csv}\n", flush=True)

    # Side-by-side comparison
    print(f"{'model':<55} {'AP@0.5':>8} {'AP@0.7':>8} {'MOTA':>8} {'IDF1':>8} {'IDsw':>6} {'FP':>6}", flush=True)
    for r in rows:
        print(f"{r['model']:<55} {r['AP@0.50']:>8.3f} {r['AP@0.70']:>8.3f} "
              f"{r['MOTA']:>8.3f} {r['IDF1']:>8.3f} {int(r['IDsw']):>6d} {int(r['FP']):>6d}",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
