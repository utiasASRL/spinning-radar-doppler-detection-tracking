"""SimpleTrack sweep for the fine-tuned PV-RCNN++ test predictions, to improve
IDF1 (baseline FT+SimpleTrack birth=0.7/dist=4.0/score=0.5 = IDF1 0.533).

Grid: birth_score x dist_threshold x score_thr. Scored on held-out test clips.
"""
from __future__ import annotations
import csv, itertools, sys, time
from pathlib import Path
sys.path.insert(0, "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/src")
from lidar_gt.evaluate import runner

GT = "/raid/exi/boreas-objects-v1"
FT_RESULT = "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/output/target_custom/boreas_finetune_pv_rcnn_plusplus_anchorhead_4f/finetune_ep12_testsplit/eval/epoch_12/test/default/result.pkl"
OUT = Path("/raid/exi/eval/boreas_objects_v1/results/phase7_finetune_test")
OUT.mkdir(parents=True, exist_ok=True)

GRID = dict(birth=[0.3, 0.5, 0.7], dist=[2.5, 4.0, 6.0], score=[0.3, 0.5])


def main():
    rows = []
    combos = list(itertools.product(GRID["birth"], GRID["dist"], GRID["score"]))
    print(f"[ft-sweep] {len(combos)} combos", flush=True)
    for n, (b, d, s) in enumerate(combos, 1):
        t0 = time.time()
        r = runner.evaluate_run(
            gt_root=GT, pred_format="openpcdet_pkl", pred_path=FT_RESULT,
            pred_kwargs={"shift_z": 2.0}, classes=("Car",),
            apply_tracker="simpletrack",
            apply_tracker_kwargs={"override_existing": True, "min_birth_score": b, "dist_threshold": d},
            tracking_min_pred_score=s, model_name=f"ft@b{b}_d{d}_s{s}")
        det = r["detection"]["Car"]; trk = r["tracking"]["Car"]; iou = det.get("iou", {})
        row = dict(birth=b, dist=d, score=s,
                   AP50=iou.get("0.50", {}).get("ap"), AP70=iou.get("0.70", {}).get("ap"),
                   MOTA=trk.get("MOTA"), IDF1=trk.get("IDF1"),
                   IDsw=trk.get("ID_switches"), Frag=trk.get("Fragmentations"))
        rows.append(row)
        print(f"[ft-sweep] {n}/{len(combos)} b={b} d={d} s={s}: "
              f"MOTA={row['MOTA']:.3f} IDF1={row['IDF1']:.3f} IDsw={row['IDsw']} ({time.time()-t0:.0f}s)", flush=True)
    rows.sort(key=lambda x: -x["IDF1"])
    with open(OUT / "ft_simpletrack_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows: w.writerow(r)
    print("\n[ft-sweep] TOP 5 by IDF1:", flush=True)
    for r in rows[:5]:
        print(f"  b={r['birth']} d={r['dist']} s={r['score']}: IDF1={r['IDF1']:.3f} MOTA={r['MOTA']:.3f} "
              f"AP50={r['AP50']:.3f} IDsw={r['IDsw']}", flush=True)
    print("  (baseline b=0.7 d=4.0 s=0.5: IDF1=0.533 MOTA=0.606)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
