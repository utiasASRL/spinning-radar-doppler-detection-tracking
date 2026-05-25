"""Evaluate the fine-tuned PV-RCNN++ on the held-out TEST split (5 clips, 749
frames, never seen in train or val-selection).

Checkpoint selected by best val AP@0.7 = epoch 12.

Runs:
  1. test.py inference on the test split (DATA_SPLIT.test=test override)
  2. score result.pkl with sweep tracker (birth=0.7/dist=4.0/score=0.5)
  3. score again + xyz classical refiner
Writes phase7_finetune_test/results.csv.
"""
from __future__ import annotations

import csv
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/src")

from lidar_gt.evaluate import pred_adapters, post_track, runner
from lidar_gt.postprocess.classical_track_refiner import refine_tracked_preds

MS3D_TOOLS = Path("/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/tools")
CFG = "cfgs/target_custom/boreas_finetune_pv_rcnn_plusplus_anchorhead_4f.yaml"
CKPT = "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/output/target_custom/boreas_finetune_pv_rcnn_plusplus_anchorhead_4f/boreas_objects_v1_anchor_s4/ckpt/checkpoint_epoch_12.pth"
EVAL_ROOT = Path("/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/output/target_custom/boreas_finetune_pv_rcnn_plusplus_anchorhead_4f")
EXTRA_TAG = "finetune_ep12_testsplit"
GT_ROOT = "/raid/exi/boreas-objects-v1"
OUT_DIR = Path("/raid/exi/eval/boreas_objects_v1/results/phase7_finetune_test")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CLS_TO_ID = {"Car": 1, "Pedestrian": 2, "Cyclist": 3}


def run_inference():
    log = EVAL_ROOT.parent / f"{EXTRA_TAG}.log"
    cmd = ["/home/exi/miniconda3/envs/ms3d/bin/python", "test.py",
           "--cfg_file", CFG, "--ckpt", CKPT, "--batch_size", "2", "--workers", "2",
           "--extra_tag", EXTRA_TAG, "--save_to_file",
           "--set", "DATA_CONFIG.DATA_SPLIT.test", "test"]
    print(f"[ft-test] inference (test split) -> {log}", flush=True)
    subprocess.run(cmd, cwd=str(MS3D_TOOLS),
                   env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
                   stdout=open(log, "w"), stderr=subprocess.STDOUT)
    cands = list((EVAL_ROOT / EXTRA_TAG).rglob("result.pkl"))
    if not cands:
        raise RuntimeError(f"no result.pkl under {EVAL_ROOT/EXTRA_TAG}; see {log}")
    return sorted(cands, key=lambda p: p.stat().st_mtime)[-1]


def to_ms3d_pkl(preds, out_path):
    out = {}
    for fid, e in preds.items():
        n = e["boxes"].shape[0]
        if n == 0:
            out[fid] = {"gt_boxes": np.zeros((0, 9), np.float32),
                        "num_pts": np.zeros(0, np.int64),
                        "memory_counter": np.zeros(0, np.int64),
                        "track_ids": np.zeros(0, np.int64)}
            continue
        arr = np.zeros((n, 9), np.float32)
        arr[:, :7] = e["boxes"]; arr[:, 2] += 2.0
        arr[:, 7] = [CLS_TO_ID.get(c, 0) for c in e["classes"]]
        arr[:, 8] = e["scores"]
        out[fid] = {"gt_boxes": arr, "num_pts": np.zeros(n, np.int64),
                    "memory_counter": np.zeros(n, np.int64),
                    "track_ids": e["track_ids"].astype(np.int64)}
    with open(out_path, "wb") as f:
        pickle.dump(out, f)


def score(name, pkl_path):
    r = runner.evaluate_run(
        gt_root=GT_ROOT, pred_format="ms3d_pkl", pred_path=str(pkl_path),
        pred_kwargs={"shift_z": 2.0}, classes=("Car",), apply_tracker=None,
        tracking_min_pred_score=0.5, min_pred_score=0.0, model_name=name)
    cls = "Car"; det = r["detection"].get(cls, {}); trk = r["tracking"].get(cls, {})
    iou = det.get("iou", {}); rng = (det.get("range_ap_iou", {}) or {}).get("0.50", {}) or {}
    raw = det.get("raw_iou_0.5", {}) or {}
    print(f"   {name}: AP@0.5={iou.get('0.50',{}).get('ap'):.3f} AP@0.7={iou.get('0.70',{}).get('ap'):.3f} "
          f"MOTA={trk.get('MOTA'):.3f} IDF1={trk.get('IDF1'):.3f} cov={r.get('frame_coverage'):.3f}", flush=True)
    return {"phase": "phase7_finetune_test", "model": name, "video": "",
            "group": "finetune-pvrcnn", "tracker": "simpletrack-sweep",
            "AP@0.25": (iou.get("0.25") or {}).get("ap"), "AP@0.50": (iou.get("0.50") or {}).get("ap"),
            "AP@0.70": (iou.get("0.70") or {}).get("ap"), "mAP_dist": det.get("mAP_dist"),
            "AP_0-30m": (rng.get("0.0-30.0m") or {}).get("ap"), "AP_30-50m": (rng.get("30.0-50.0m") or {}).get("ap"),
            "AP_50-75m": (rng.get("50.0-75.0m") or {}).get("ap"), "TP": raw.get("tp"), "FP": raw.get("fp"),
            "FN": raw.get("fn"), "Prec": raw.get("precision"), "Recall": raw.get("recall"),
            "MOTA": trk.get("MOTA"), "MOTP": trk.get("MOTP"), "IDF1": trk.get("IDF1"),
            "IDsw": trk.get("ID_switches"), "Frag": trk.get("Fragmentations"),
            "MT": trk.get("mostly_tracked"), "PT": trk.get("partially_tracked"), "ML": trk.get("mostly_lost"),
            "trk_R@50": trk.get("track_recall_50"), "coverage": r.get("frame_coverage")}


def main():
    rpkl = run_inference()
    print(f"[ft-test] result.pkl: {rpkl}", flush=True)
    preds = pred_adapters.load("openpcdet_pkl", str(rpkl), shift_z=2.0)
    tracked = post_track.apply_simpletrack(preds, gt_root=GT_ROOT, classes=("Car",),
                                           min_birth_score=0.7, dist_threshold=4.0, override_existing=True)
    p_no = Path("/raid/exi/eval/boreas_objects_v1/_debug/finetune_ep12_test_tracked.pkl")
    to_ms3d_pkl(tracked, p_no)
    rows = [score("finetune_pvrcnn_ep12@test+sweep", p_no)]
    refined = refine_tracked_preds(tracked, classes=("Car",), smoothing=0.02, do_xyz=True, do_size=False, do_yaw=False)
    p_ref = Path("/raid/exi/eval/boreas_objects_v1/_debug/finetune_ep12_test_refined.pkl")
    to_ms3d_pkl(refined, p_ref)
    rows.append(score("finetune_pvrcnn_ep12@test+sweep+xyz_refiner", p_ref))

    cols = list(rows[0].keys())
    with open(OUT_DIR / "results.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in rows: w.writerow([r[c] for c in cols])
    print(f"[ft-test] wrote {OUT_DIR/'results.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
