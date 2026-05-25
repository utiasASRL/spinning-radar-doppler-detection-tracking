"""Poll the fine-tune ckpt dir; for each new epoch_N.pth, run inference on
the val split and score it via our eval harness. Append to val_curve.csv.

Usage: python scripts/monitor_finetune_val.py
"""
from __future__ import annotations

import csv
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/src")

from lidar_gt.evaluate import runner

MS3D_TOOLS = Path("/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/tools")
CKPT_DIR = Path("/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/output/target_custom/boreas_finetune_pv_rcnn_plusplus_anchorhead_4f/boreas_objects_v1_anchor_s4/ckpt")
EVAL_OUT_ROOT = Path("/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/output/target_custom/boreas_finetune_pv_rcnn_plusplus_anchorhead_4f")
CFG_FILE = "cfgs/target_custom/boreas_finetune_pv_rcnn_plusplus_anchorhead_4f.yaml"
VAL_CURVE = Path("/raid/exi/eval/boreas_objects_v1/finetune_pvrcnn/val_curve.csv")
GT_ROOT = "/raid/exi/boreas-objects-v1"

# Boreas Vehicle GT == this model's Vehicle class but our scorer matches "Car".
# Our gt_loader returns "Car" for Boreas type=Car; we need to relabel preds.

CHECK_INTERVAL_S = 60


def _epoch_num(p: Path) -> int:
    m = re.match(r"checkpoint_epoch_(\d+)\.pth", p.name)
    return int(m.group(1)) if m else -1


def _train_loss_at_epoch(epoch: int) -> float | None:
    """Scan train.log for the loss reported at end of given epoch."""
    log = Path("/raid/exi/eval/boreas_objects_v1/finetune_pvrcnn/train.log")
    if not log.is_file():
        return None
    losses = []
    pat = re.compile(rf"epoch: {epoch}/\d+.*loss=([\d.]+)")
    with open(log) as f:
        for ln in f:
            m = pat.search(ln)
            if m:
                losses.append(float(m.group(1)))
    return losses[-1] if losses else None


def _run_inference(ckpt_path: Path, extra_tag: str) -> Path:
    """Run test.py with the given ckpt, return the result.pkl path."""
    cmd = [
        "/home/exi/miniconda3/envs/ms3d/bin/python", "test.py",
        "--cfg_file", CFG_FILE,
        "--ckpt", str(ckpt_path),
        "--batch_size", "2",
        "--workers", "2",
        "--extra_tag", extra_tag,
        "--save_to_file",
    ]
    env_log = EVAL_OUT_ROOT.parent / f"val_monitor_{extra_tag}.log"
    env_log.parent.mkdir(parents=True, exist_ok=True)
    print(f"[val] running inference for {ckpt_path.name} -> log {env_log}", flush=True)
    # test.py exits rc=1 because CustomDataset.evaluation raises NotImplementedError
    # on non-KITTI eval. Inference + result.pkl save happen BEFORE that exit, so
    # we look for the pkl regardless of rc.
    subprocess.run(
        cmd, cwd=str(MS3D_TOOLS),
        env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": "1"},
        stdout=open(env_log, "w"), stderr=subprocess.STDOUT,
    )
    # result.pkl lives at output/.../{extra_tag}/eval/epoch_<N>/val/default/result.pkl
    tag_dir = EVAL_OUT_ROOT / extra_tag
    cands = list(tag_dir.rglob("result.pkl"))
    if not cands:
        raise RuntimeError(f"no result.pkl found under {tag_dir}; see {env_log}")
    return sorted(cands, key=lambda p: p.stat().st_mtime)[-1]


def _score(result_pkl: Path) -> dict:
    """Score the result.pkl through our eval harness against Boreas GT."""
    r = runner.evaluate_run(
        gt_root=GT_ROOT,
        pred_format="openpcdet_pkl",
        pred_path=str(result_pkl),
        pred_kwargs={"shift_z": 2.0},
        classes=("Car",),
        apply_tracker="simpletrack",
        apply_tracker_kwargs={
            "override_existing": True,
            "min_birth_score": 0.5,
            "dist_threshold": 4.0,
        },
        tracking_min_pred_score=0.5,
        model_name="finetune_val",
    )
    cls = "Car"
    det = r["detection"].get(cls, {})
    trk = r["tracking"].get(cls, {})
    iou = det.get("iou", {})
    raw = det.get("raw_iou_0.5", {})
    return {
        "AP@0.25": (iou.get("0.25") or {}).get("ap"),
        "AP@0.50": (iou.get("0.50") or {}).get("ap"),
        "AP@0.70": (iou.get("0.70") or {}).get("ap"),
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
    VAL_CURVE.parent.mkdir(parents=True, exist_ok=True)
    new_file = not VAL_CURVE.is_file()
    cols = ["epoch","train_loss","AP@0.25","AP@0.50","AP@0.70",
            "Prec","Recall","TP","FP","FN","MOTA","IDF1","IDsw","coverage"]
    if new_file:
        with open(VAL_CURVE, "w", newline="") as f:
            csv.writer(f).writerow(cols)

    done = set()
    if not new_file:
        with open(VAL_CURVE) as f:
            r = csv.DictReader(f)
            done = {int(row["epoch"]) for row in r if row.get("epoch", "").isdigit()}

    while True:
        ckpts = sorted([p for p in CKPT_DIR.glob("checkpoint_epoch_*.pth")],
                       key=_epoch_num)
        for ck in ckpts:
            ep = _epoch_num(ck)
            if ep in done or ep < 0:
                continue
            try:
                tag = f"val_monitor_e{ep}"
                rpkl = _run_inference(ck, tag)
                row = _score(rpkl)
                row["epoch"] = ep
                row["train_loss"] = _train_loss_at_epoch(ep)
                with open(VAL_CURVE, "a", newline="") as f:
                    csv.writer(f).writerow([row.get(c) for c in cols])
                print(f"[val] epoch {ep}: AP@0.5={row['AP@0.50']:.3f} "
                      f"MOTA={row['MOTA']:.3f} loss={row['train_loss']}", flush=True)
                done.add(ep)
            except Exception as e:
                print(f"[val] epoch {ep} FAILED: {e}", flush=True)
                done.add(ep)  # don't retry endlessly
        time.sleep(CHECK_INTERVAL_S)


if __name__ == "__main__":
    sys.exit(main() or 0)
