"""Score the single-model MS3D temporal refinement run.

Two things:
  (1) DETECTION on the smoothed final_ps_dict (ms3d_pkl adapter) -> AP@0.5/0.7,
      recall. Confirms recall is preserved (ensemble collapsed to 0.355).
  (2) TRACKING using MS3D's NATIVE track IDs (from tracks_world_veh_all.pkl),
      not SimpleTrack re-tracking -> IDF1/IDsw/MOTA/MT/ML/Frag.

Reference (FT detector + online SimpleTrack, sweep winner): IDF1=0.533,
MOTA=0.606, AP@0.5=0.928, AP@0.7=0.860.
"""
from __future__ import annotations
import sys, pickle
import numpy as np

SRC = "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/src"
MS3D = "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D"
sys.path.insert(0, SRC); sys.path.append(MS3D)
from lidar_gt.evaluate import gt_loader, pred_adapters
from lidar_gt.evaluate.metrics import tracking as trk_metrics
from lidar_gt.evaluate.metrics import detection as det_metrics
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.utils import ms3d_utils
from pcdet.utils.tracker_utils import get_frame_track_boxes
from pcdet.utils.transform_utils import world_to_ego
from pcdet.utils.compatibility_utils import get_pose

PSL = MS3D + "/tools/cfgs/target_custom/label_generation/round1_objects/ft_single_refine_zfix/ps_labels"
DATA_CFG = MS3D + "/tools/cfgs/dataset_configs/custom_dataset_da_finetune_test.yaml"
GT = "/raid/exi/boreas-objects-v1"
SHIFT_Z = 2.0


def build_native_preds(tracks_all, frames, dataset):
    preds = {}
    for fid in frames:
        tb = get_frame_track_boxes(tracks_all, fid, frame2box_key=None)
        if len(tb):
            pose = get_pose(dataset, fid)
            _, ego = world_to_ego(pose, boxes=tb.copy())
            boxes = ego[:, :7].astype(np.float32).copy()
            boxes[:, 2] -= SHIFT_Z                      # un-shift to GT lidar frame
            tids = tb[:, -1].astype(np.int64)
            scores = tb[:, 7].astype(np.float32)
        else:
            boxes = np.empty((0, 7), np.float32); tids = np.empty((0,), np.int64); scores = np.empty((0,), np.float32)
        preds[fid] = {"boxes": boxes, "track_ids": tids, "scores": scores,
                      "classes": np.array(["Car"] * len(boxes), dtype=object)}
    return preds


def main():
    cfg_from_yaml_file(DATA_CFG, cfg)
    dataset = ms3d_utils.load_dataset(cfg, split="train")

    final_ps = pickle.load(open(PSL + "/final_ps_dict.pkl", "rb"))
    tracks_all = pickle.load(open(PSL + "/tracks_world_veh_all.pkl", "rb"))
    print(f"final_ps frames={len(final_ps)}  veh_all tracks={len(tracks_all)}", flush=True)

    gt_det = gt_loader.load_gt(GT, split="labelled", label_kind="detection")
    gt_trk = gt_loader.load_gt(GT, split="labelled", label_kind="tracking")
    frames = [f for f in final_ps.keys() if f in gt_trk]
    print(f"scoring frames={len(frames)}", flush=True)

    # (1) detection on smoothed labels
    det_preds = pred_adapters.load("ms3d_pkl", PSL + "/final_ps_dict.pkl", shift_z=SHIFT_Z)
    det_frames = [f for f in frames if f in det_preds]
    dr = det_metrics.evaluate_detection_class(
        preds={f: det_preds[f] for f in det_frames}, gt={f: gt_det[f] for f in det_frames},
        class_name="Car", iou_thresholds=(0.25, 0.5, 0.7), dist_thresholds=(0.5, 1.0, 2.0, 4.0),
        range_bins=((0.0, 30.0), (30.0, 50.0), (50.0, 75.0)), ignore_classes=("Misc",), min_pred_score=0.0)
    iou = dr.get("iou", {}); raw = dr.get("raw_iou_0.5", {})
    print(f"\n[DETECTION on smoothed final_ps_dict]  AP@0.5={iou.get('0.50',{}).get('ap'):.3f} "
          f"AP@0.7={iou.get('0.70',{}).get('ap'):.3f}  recall@0.5={raw.get('recall'):.3f}", flush=True)

    # (2) tracking with native MS3D IDs, at two score thresholds
    preds = build_native_preds(tracks_all, frames, dataset)
    gt_trk_r = {f: gt_trk[f] for f in frames}
    for thr in (0.3, 0.5):
        r = trk_metrics.evaluate_tracking_class(preds=preds, gt=gt_trk_r, class_name="Car",
                                                iou_threshold=0.5, min_pred_score=thr)
        print(f"[TRACKING native MS3D ids @score>={thr}]  IDF1={r.get('IDF1'):.3f} "
              f"MOTA={r.get('MOTA'):.3f} IDsw={r.get('ID_switches')} Frag={r.get('Fragmentations')} "
              f"MT={r.get('MT')} ML={r.get('ML')} recall={r.get('recall_perframe'):.3f}", flush=True)

    print("\n(reference FT + online SimpleTrack: IDF1=0.533 MOTA=0.606 AP@0.5=0.928 AP@0.7=0.860)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
