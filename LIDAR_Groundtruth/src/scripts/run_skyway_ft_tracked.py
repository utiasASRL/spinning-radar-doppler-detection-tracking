"""Skyway video: fine-tuned PV-RCNN++ detections + SimpleTrack with ORIGINAL
(default) settings (dist=2.5, birth=0.3, max_age=12), NO xyz refiner.
Adds track IDs to the FT boxes (the existing finetune_pvrcnn video had no tracker).
"""
from __future__ import annotations
import json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/src")
from lidar_gt.evaluate import post_track

FT_RESULT = "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/output/target_custom/boreas_finetune_pv_rcnn_plusplus_anchorhead_4f/skyway_ft_nms02/eval/epoch_12/train/default/result.pkl"
SKYWAY_CLIP = "/raid/exi/boreas-2024-12-04-11-45"
WORK_PKL = "/raid/exi/ms3d_workdir/boreas_skyway_ft/sequences/skyway/skyway.pkl"
PREDS_OUT = Path("/raid/exi/boreas-2024-12-04-11-45/eric_viz_out/ft_simpletrack/preds")
NAME2LAB = {"Vehicle": 0, "Pedestrian": 1, "Cyclist": 2, "Car": 0}


def main():
    res = {d["frame_id"]: d for d in pickle.load(open(FT_RESULT, "rb"))}
    # build preds dict (boxes in lidar frame, as the result.pkl stores them)
    preds = {}
    for fid, d in res.items():
        b = np.asarray(d["boxes_lidar"])[:, :7].astype(np.float32)
        preds[fid] = {"boxes": b, "scores": np.asarray(d["score"], np.float32),
                      "classes": np.asarray(d["name"], object),
                      "track_ids": np.full(len(b), -1, np.int64)}
    print(f"loaded {len(preds)} frames; applying SimpleTrack (DEFAULTS: dist=2.5 birth=0.3 max_age=12)", flush=True)
    tracked = post_track.apply_simpletrack(
        preds, gt_root=SKYWAY_CLIP, classes=("Vehicle",),
        dist_threshold=2.5, min_birth_score=0.3, max_age=12,   # original/default settings
        override_existing=True)

    PREDS_OUT.mkdir(parents=True, exist_ok=True)
    infos = pickle.load(open(WORK_PKL, "rb"))
    keep = {str(i["frame_id"]) for i in infos if 4 <= i["point_cloud"]["sample_idx"] <= 204}
    nw = 0
    for fid, e in tracked.items():
        if fid not in keep:
            continue
        b = np.asarray(e["boxes"]); s = np.asarray(e["scores"])
        tids = e.get("track_ids")
        json.dump({"frame": fid, "model": "ft_simpletrack",
                   "bboxes_3d": b[:, :7].tolist() if len(b) else [],
                   "scores_3d": s.tolist() if len(s) else [],
                   "labels_3d": [NAME2LAB.get(c, 0) for c in e["classes"]],
                   "track_ids": [int(t) for t in tids] if tids is not None else None},
                  open(PREDS_OUT / f"{fid}.json", "w")); nw += 1
    print(f"wrote {nw} json preds -> {PREDS_OUT}", flush=True)
    print("DONE. render: boreas_run.py --model ft_simpletrack --stage render+video", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
