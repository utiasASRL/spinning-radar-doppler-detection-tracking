"""FT-ensemble re-test with the two fixes: (1) FT detections z-shifted +2.0 into
the MS3D working frame (so they actually cluster with cross-domain boxes), and
(2) per-source DISCARD via replication — the z-fixed FT is listed 4x so an
FT-only cluster reaches DISCARD=4 and survives on its own, while cross-domain
boxes still need 4-way consensus (the user's "trust FT alone, others must agree").

Sources: FT(4x, weight3) + Lyft a/c(weight2) + nuScenes a/c(weight1) +
Waymo-PVRCNN a/c(weight3), all _fttest on the held-out test clips.
Config copied from ms3d_v3_321 (DISCARD=[4,4,2], proper track-filtering).
"""
from __future__ import annotations
import glob, subprocess, sys, pickle
from pathlib import Path
import numpy as np, yaml
sys.path.insert(0, "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/src")
from lidar_gt.evaluate import runner

MS3D = Path("/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D")
MS3D_PY = "/home/exi/miniconda3/envs/ms3d/bin/python"
MZ = MS3D / "output/model_zoo"
DATA_CFG = MS3D / "tools/cfgs/dataset_configs/custom_dataset_da_finetune_test.yaml"
SRC_PS = MS3D / "tools/cfgs/target_custom/label_generation/round1_objects/ms3d_v3_pvrcnn_lyft_nus_321/cfgs/ps_config.yaml"
FT_ZFIX = "/raid/exi/eval/boreas_objects_v1/_debug/ft_anchor_test_zshift2.pkl"
GT = "/raid/exi/boreas-objects-v1"
NAME = "ft_ens_persrc"


def src(model_glob):
    return sorted(glob.glob(str(MZ / f"**/cfgs/{model_glob}/default/eval/epoch_*/val/*_fttest/result.pkl"), recursive=True))


def main():
    lyft = src("lyft_voxel_rcnn_anchorhead_3f_xyzt_allcls") + src("lyft_voxel_rcnn_centerhead_3f_xyzt_allcls")
    nusc = src("nuscenes_voxel_rcnn_anchorhead_10f_xyzt_allcls") + src("nuscenes_voxel_rcnn_centerhead_10f_xyzt_allcls")
    wpv = src("waymo_pv_rcnn_plusplus_resnet_anchorhead_4f_xyzt_allcls") + src("waymo_pv_rcnn_plusplus_resnet_centerhead_4f_xyzt_allcls")
    print(f"  cross-domain _fttest: lyft={len(lyft)} nusc={len(nusc)} waymo_pvrcnn={len(wpv)}; FT=4x(zfix)", flush=True)
    lines = [f"{FT_ZFIX},3,3,3"] * 4 + [f"{p},2,2,2" for p in lyft] + [f"{p},1,1,1" for p in nusc] + [f"{p},3,3,3" for p in wpv]

    var = MS3D / "tools/cfgs/target_custom/label_generation/round1_objects" / NAME
    cfgd = var/"cfgs"; psl = var/"ps_labels"; cfgd.mkdir(parents=True, exist_ok=True); psl.mkdir(parents=True, exist_ok=True)
    ens = cfgd/"ensemble_detections.txt"; ens.write_text("\n".join(lines)+"\n")
    cfg = yaml.load(SRC_PS.read_text(), Loader=yaml.Loader)
    cfg["DETS_TXT"]=str(ens); cfg["SAVE_DIR"]=str(psl); cfg["DATA_CONFIG_PATH"]=str(DATA_CFG)
    ps = cfgd/"ps_config.yaml"; ps.write_text(yaml.dump(cfg, sort_keys=False))
    log = var/"fusion.log"
    stages = [["ensemble_kbf.py","--ps_cfg",str(ps)],
              ["generate_tracks.py","--ps_cfg",str(ps),"--cls_id","1"],
              ["generate_tracks.py","--ps_cfg",str(ps),"--cls_id","1","--static_veh"],
              ["generate_tracks.py","--ps_cfg",str(ps),"--cls_id","2"],
              ["temporal_refinement.py","--ps_cfg",str(ps)]]
    with open(log,"w") as f:
        for st in stages:
            print(f"  [{NAME}] {st[0]} {' '.join(st[3:])}", flush=True); f.write(f"\n$ {' '.join(st)}\n"); f.flush()
            if subprocess.run([MS3D_PY,*st],cwd=str(MS3D/"tools"),stdout=f,stderr=subprocess.STDOUT).returncode!=0:
                print(f"  [{NAME}] FAILED {st[0]} (see {log})",flush=True); return 1
    pkl = psl/"final_ps_dict.pkl"
    r = runner.evaluate_run(gt_root=GT, pred_format="ms3d_pkl", pred_path=str(pkl), pred_kwargs={"shift_z":2.0},
        classes=("Car",), apply_tracker="simpletrack",
        apply_tracker_kwargs={"override_existing":True,"min_birth_score":0.7,"dist_threshold":4.0},
        tracking_min_pred_score=0.5, model_name="FT_ens_persrc")
    d=r["detection"]["Car"]; t=r["tracking"].get("Car",{}); iou=d.get("iou",{}); raw=d.get("raw_iou_0.5",{})
    print(f"\n  FT_ens_persrc: AP@0.5={iou.get('0.50',{}).get('ap'):.3f} AP@0.7={iou.get('0.70',{}).get('ap'):.3f} "
          f"recall={raw.get('recall'):.3f} MOTA={t.get('MOTA'):.3f} IDF1={t.get('IDF1'):.3f} IDsw={t.get('ID_switches')}", flush=True)
    print("  (ref FT-alone+SimpleTrack: AP@0.5=0.928 AP@0.7=0.860 IDF1=0.533 IDsw=2055)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
