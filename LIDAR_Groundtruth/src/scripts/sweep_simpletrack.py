"""Sweep SimpleTrack post-hoc tracker params on two models.

Grid: birth_score x dist_threshold x tracking_min_pred_score on
  - pvrcnn_plusplus_anchor_s4 (best non-MS3D detector)
  - ms3d_plus_baseline (best fusion)

Writes a single results.csv to phase5_simpletrack_sweep/.
"""
from __future__ import annotations

import csv
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/src")

from lidar_gt.evaluate import runner

GT_ROOT = "/raid/exi/boreas-objects-v1"
OUT_DIR = Path("/raid/exi/eval/boreas_objects_v1/results/phase5_simpletrack_sweep")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    ("pvrcnn_plusplus_anchor_s4",
     "openpcdet_pkl",
     "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/output/model_zoo/waymo_pretrained/cfgs/waymo_pv_rcnn_plusplus_resnet_anchorhead_4f_xyzt_allcls/default/eval/epoch_4/val/waymopv4xyzt_custom4xyzt_notta_objects/result.pkl",
     {"shift_z": 2.0}),
    ("ms3d_plus_baseline",
     "ms3d_pkl",
     "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/tools/cfgs/target_custom/label_generation/round1_objects/ms3d_plus/ps_labels/final_ps_dict.pkl",
     {"shift_z": 2.0}),
]

GRID = {
    "birth_score":    [0.3, 0.5, 0.7],
    "dist_threshold": [1.5, 2.5, 4.0],
    "score_thr":      [0.3, 0.5],
}


def _flatten(r: dict, name: str) -> dict:
    cls = "Car"
    det = r.get("detection", {}).get(cls, {}) or {}
    trk = r.get("tracking", {}).get(cls, {}) or {}
    iou = det.get("iou", {}) or {}
    rng = (det.get("range_ap_iou", {}) or {}).get("0.50", {}) or {}
    raw = det.get("raw_iou_0.5", {}) or {}
    return {
        "model": name,
        "AP@0.25": iou.get("0.25", {}).get("ap"),
        "AP@0.50": iou.get("0.50", {}).get("ap"),
        "AP@0.70": iou.get("0.70", {}).get("ap"),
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


def main():
    out_csv = OUT_DIR / "results.csv"
    cols = ["model","AP@0.25","AP@0.50","AP@0.70","mAP_dist","AP_0-30m","AP_30-50m","AP_50-75m",
            "TP","FP","FN","Prec","Recall","MOTA","MOTP","IDF1","IDsw","Frag","MT","PT","ML",
            "trk_R@50","coverage"]
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        f.flush()
        combos = list(itertools.product(
            GRID["birth_score"], GRID["dist_threshold"], GRID["score_thr"]
        ))
        total = len(combos) * len(MODELS)
        n = 0
        for (base_name, pred_format, pred_path, pred_kwargs) in MODELS:
            for birth, dist, score_thr in combos:
                n += 1
                name = f"{base_name}@birth={birth}_dist={dist}_score={score_thr}"
                print(f"[sweep] {n}/{total} {name}", file=sys.stderr, flush=True)
                t0 = time.time()
                r = runner.evaluate_run(
                    gt_root=GT_ROOT,
                    pred_format=pred_format, pred_path=pred_path,
                    pred_kwargs=pred_kwargs,
                    classes=("Car",),
                    apply_tracker="simpletrack",
                    apply_tracker_kwargs={
                        "override_existing": True,
                        "min_birth_score": float(birth),
                        "dist_threshold": float(dist),
                    },
                    tracking_min_pred_score=float(score_thr),
                    model_name=name,
                )
                row = _flatten(r, name)
                w.writerow([row.get(c) for c in cols])
                f.flush()
                print(f"   done in {time.time()-t0:.1f}s  "
                      f"MOTA={row['MOTA']:.3f} IDF1={row['IDF1']:.3f} "
                      f"AP@0.5={row['AP@0.50']:.3f}", file=sys.stderr, flush=True)
    print(f"[sweep] wrote {out_csv}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main() or 0)
