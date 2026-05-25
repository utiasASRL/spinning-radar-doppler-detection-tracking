"""Fuse the skyway cross-domain sources into the ms3d_pvrcnnW_voxL_voxN_w321
ensemble, then SimpleTrack sweep + xyz-refiner, then write per-frame JSON preds
for the skyway projection video (model 'ms3d_pvrcnn321').

Weights match ms3d_v3_pvrcnn_lyft_nus_321: Waymo PVRCNN=3, Lyft Voxel=2, nuScenes Voxel=1.
Fusion config copied from ms3d_v3_pvrcnn_lyft_nus_321 (DISCARD=[4,4,2] etc).
Run AFTER run_ms3d_variants_skyway finishes.
"""
from __future__ import annotations
import glob, json, pickle, subprocess, sys
from pathlib import Path
import numpy as np
import yaml

sys.path.insert(0, "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/src")
from lidar_gt.evaluate import pred_adapters, post_track
from lidar_gt.postprocess.classical_track_refiner import refine_tracked_preds

MS3D = Path("/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D")
MS3D_PY = "/home/exi/miniconda3/envs/ms3d/bin/python"
MZ = MS3D / "output/model_zoo"
SKYWAY_DA = MS3D / "tools/cfgs/dataset_configs/custom_dataset_da_skyway.yaml"
SRC_PS = MS3D / "tools/cfgs/target_custom/label_generation/round1_objects/ms3d_v3_pvrcnn_lyft_nus_321/cfgs/ps_config.yaml"
NAME = "ms3d_v3_skyway_321"
WORK_PKL = "/raid/exi/ms3d_workdir/boreas_skyway_ft/sequences/skyway/skyway.pkl"
PREDS_OUT = Path("/raid/exi/boreas-2024-12-04-11-45/eric_viz_out/ms3d_pvrcnn321/preds")
CLS_TO_ID = {"Car": 1, "Vehicle": 1, "Pedestrian": 2, "Cyclist": 3}


def src_paths(model_glob):
    return sorted(glob.glob(str(MZ / f"**/cfgs/{model_glob}/default/eval/epoch_*/val/*_skyway/result.pkl"), recursive=True))


def build_dets_txt(ens_path):
    lyft = src_paths("lyft_voxel_rcnn_anchorhead_3f_xyzt_allcls") + src_paths("lyft_voxel_rcnn_centerhead_3f_xyzt_allcls")
    nusc = src_paths("nuscenes_voxel_rcnn_anchorhead_10f_xyzt_allcls") + src_paths("nuscenes_voxel_rcnn_centerhead_10f_xyzt_allcls")
    wpv = src_paths("waymo_pv_rcnn_plusplus_resnet_anchorhead_4f_xyzt_allcls") + src_paths("waymo_pv_rcnn_plusplus_resnet_centerhead_4f_xyzt_allcls")
    print(f"  sources: lyft={len(lyft)} nusc={len(nusc)} waymo_pvrcnn={len(wpv)}", flush=True)
    lines = [f"{p},2,2,2" for p in lyft] + [f"{p},1,1,1" for p in nusc] + [f"{p},3,3,3" for p in wpv]
    ens_path.write_text("\n".join(lines) + "\n")
    return len(lines)


def fuse():
    var = MS3D / "tools/cfgs/target_custom/label_generation/round1_objects" / NAME
    cfgd = var / "cfgs"; psl = var / "ps_labels"
    cfgd.mkdir(parents=True, exist_ok=True); psl.mkdir(parents=True, exist_ok=True)
    ens = cfgd / "ensemble_detections.txt"
    n = build_dets_txt(ens)
    if n == 0:
        print("  NO SOURCES FOUND — aborting", flush=True); return None
    cfg = yaml.load(SRC_PS.read_text(), Loader=yaml.Loader)   # reuse ms3d_v3_321 fusion params
    cfg["DETS_TXT"] = str(ens); cfg["SAVE_DIR"] = str(psl); cfg["DATA_CONFIG_PATH"] = str(SKYWAY_DA)
    ps = cfgd / "ps_config.yaml"; ps.write_text(yaml.dump(cfg, sort_keys=False))
    log = var / "fusion.log"
    stages = [["ensemble_kbf.py", "--ps_cfg", str(ps)],
              ["generate_tracks.py", "--ps_cfg", str(ps), "--cls_id", "1"],
              ["generate_tracks.py", "--ps_cfg", str(ps), "--cls_id", "1", "--static_veh"],
              ["generate_tracks.py", "--ps_cfg", str(ps), "--cls_id", "2"],
              ["temporal_refinement.py", "--ps_cfg", str(ps)]]
    with open(log, "w") as f:
        for st in stages:
            print(f"  [{NAME}] {st[0]} {' '.join(st[3:])}", flush=True)
            f.write(f"\n$ {' '.join(st)}\n"); f.flush()
            rc = subprocess.run([MS3D_PY, *st], cwd=str(MS3D / "tools"), stdout=f, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                print(f"  [{NAME}] FAILED {st[0]} rc={rc} (see {log})", flush=True); return None
    return psl / "final_ps_dict.pkl"


def to_json(preds):
    PREDS_OUT.mkdir(parents=True, exist_ok=True)
    infos = pickle.load(open(WORK_PKL, "rb"))
    out_fids = {str(i["frame_id"]) for i in infos if 4 <= i["point_cloud"]["sample_idx"] <= 204}
    nw = 0
    for fid, e in preds.items():
        if fid not in out_fids:
            continue
        b = np.asarray(e["boxes"]); s = np.asarray(e["scores"]); cls = e["classes"]
        json.dump({"frame": fid, "model": "ms3d_pvrcnn321",
                   "bboxes_3d": b[:, :7].tolist() if len(b) else [],
                   "scores_3d": s.tolist() if len(s) else [],
                   "labels_3d": [CLS_TO_ID.get(c, 0) - 1 for c in cls],
                   "track_ids": [int(t) for t in e["track_ids"]] if e.get("track_ids") is not None else None},
                  open(PREDS_OUT / f"{fid}.json", "w"))
        nw += 1
    print(f"  wrote {nw} json preds -> {PREDS_OUT}", flush=True)


def main():
    print("=== Fusing skyway ms3d_pvrcnn321 ===", flush=True)
    pkl = fuse()
    if pkl is None:
        return 1
    print("=== SimpleTrack sweep + xyz-refiner ===", flush=True)
    preds = pred_adapters.load("ms3d_pkl", str(pkl), shift_z=2.0)   # -> true lidar frame
    tracked = post_track.apply_simpletrack(preds, gt_root="/raid/exi/boreas-2024-12-04-11-45",
                                           classes=("Car",), min_birth_score=0.7,
                                           dist_threshold=4.0, override_existing=True)
    refined = refine_tracked_preds(tracked, classes=("Car",), smoothing=0.02,
                                   do_xyz=True, do_size=False, do_yaw=False)
    to_json(refined)
    print("DONE. render with: boreas_run.py --model ms3d_pvrcnn321 --stage render+video", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
