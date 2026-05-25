"""Score the pretrained Waymo PV-RCNN++ (epoch 0, no fine-tune) on the
fine-tune workdir's VAL split, using the SAME tracker params the val monitor
uses, so it's an apples-to-apples 'epoch 0' baseline for the val curve.

Output: appends an 'epoch 0' row to val_curve.csv.
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/src")

from lidar_gt.evaluate import runner

MS3D_TOOLS = Path("/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/tools")
PRETRAINED = "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/model_zoo/waymo_pretrained/waymo_pv_rcnn_plusplus_resnet_anchorhead_4f_xyzt_allcls.pth"
CFG_FILE = "cfgs/target_custom/boreas_finetune_pv_rcnn_plusplus_anchorhead_4f.yaml"
EXTRA_TAG = "preft_on_val"
EVAL_ROOT = Path("/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/output/target_custom/boreas_finetune_pv_rcnn_plusplus_anchorhead_4f")
VAL_CURVE = Path("/raid/exi/eval/boreas_objects_v1/finetune_pvrcnn/val_curve.csv")
GT_ROOT = "/raid/exi/boreas-objects-v1"


def run_inference():
    log = EVAL_ROOT.parent / f"preft_on_val.log"
    cmd = [
        "/home/exi/miniconda3/envs/ms3d/bin/python", "test.py",
        "--cfg_file", CFG_FILE,
        "--ckpt", PRETRAINED,
        "--batch_size", "2",
        "--workers", "2",
        "--extra_tag", EXTRA_TAG,
        "--save_to_file",
    ]
    print(f"[preft_on_val] inference -> log {log}", flush=True)
    subprocess.run(cmd, cwd=str(MS3D_TOOLS),
                   env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"},
                   stdout=open(log, "w"), stderr=subprocess.STDOUT)
    cands = list((EVAL_ROOT / EXTRA_TAG).rglob("result.pkl"))
    if not cands:
        raise RuntimeError(f"no result.pkl under {EVAL_ROOT / EXTRA_TAG}; see {log}")
    return sorted(cands, key=lambda p: p.stat().st_mtime)[-1]


def score(result_pkl):
    r = runner.evaluate_run(
        gt_root=GT_ROOT,
        pred_format="openpcdet_pkl",
        pred_path=str(result_pkl),
        pred_kwargs={"shift_z": 2.0},
        classes=("Car",),
        apply_tracker="simpletrack",
        apply_tracker_kwargs={
            "override_existing": True,
            "min_birth_score": 0.5,   # same as val_monitor
            "dist_threshold": 4.0,
        },
        tracking_min_pred_score=0.5,
        model_name="preft_on_val",
    )
    cls = "Car"
    det = r["detection"].get(cls, {})
    trk = r["tracking"].get(cls, {})
    iou = det.get("iou", {})
    raw = det.get("raw_iou_0.5", {})
    return {
        "epoch": 0,
        "train_loss": "",  # no training yet
        "AP@0.25": iou.get("0.25", {}).get("ap"),
        "AP@0.50": iou.get("0.50", {}).get("ap"),
        "AP@0.70": iou.get("0.70", {}).get("ap"),
        "Prec":    raw.get("precision"),
        "Recall":  raw.get("recall"),
        "TP":      raw.get("tp"),
        "FP":      raw.get("fp"),
        "FN":      raw.get("fn"),
        "MOTA":    trk.get("MOTA"),
        "IDF1":    trk.get("IDF1"),
        "IDsw":    trk.get("ID_switches"),
        "coverage": r.get("frame_coverage"),
    }


def main():
    pkl = run_inference()
    row = score(pkl)
    # Read existing val_curve, prepend epoch 0 if not already there.
    cols = ["epoch","train_loss","AP@0.25","AP@0.50","AP@0.70",
            "Prec","Recall","TP","FP","FN","MOTA","IDF1","IDsw","coverage"]
    rows = []
    if VAL_CURVE.exists():
        with open(VAL_CURVE) as f:
            r = csv.DictReader(f)
            rows = [r0 for r0 in r if str(r0.get("epoch","")) != "0"]
    rows.insert(0, {k: row.get(k, "") for k in cols})
    with open(VAL_CURVE, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r0 in rows:
            w.writerow({k: r0.get(k, "") for k in cols})
    print(f"[preft_on_val] AP@0.5={row['AP@0.50']:.3f} "
          f"MOTA={row['MOTA']:.3f} IDF1={row['IDF1']:.3f} (epoch-0 baseline)",
          flush=True)


if __name__ == "__main__":
    main()
