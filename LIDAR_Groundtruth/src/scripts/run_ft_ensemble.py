"""Build + fuse + score the fine-tuned-PV-RCNN++ ensembles on the held-out test
clips. Two configs:
  A (6-source): FT-anchor + Waymo-PVRCNN-center(pretrained) + Lyft a/c + nuScenes a/c
  B (5-source): FT-anchor + Lyft a/c + nuScenes a/c

Cross-domain sources use full sweep/TTA variants (the _fttest result.pkls).
FT-anchor uses its 4-sweep test result.pkl. Weights Waymo:Lyft:nuScenes = 3:2:1.
"""
from __future__ import annotations
import glob, subprocess, sys, time, pickle
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/src")
from lidar_gt.evaluate import runner

MS3D = Path("/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D")
MS3D_PY = "/home/exi/miniconda3/envs/ms3d/bin/python"
MZ = MS3D / "output/model_zoo"
DATA_CFG = MS3D / "tools/cfgs/dataset_configs/custom_dataset_da_finetune_test.yaml"
BASE_PS = MS3D / "tools/cfgs/target_custom/label_generation/round1_objects/ms3d_plus/cfgs/ps_config.yaml"
FT_ANCHOR = str(MS3D / "output/target_custom/boreas_finetune_pv_rcnn_plusplus_anchorhead_4f/finetune_ep12_testsplit/eval/epoch_12/test/default/result.pkl")
GT = "/raid/exi/boreas-objects-v1"

def src_paths(model_glob):
    return sorted(glob.glob(str(MZ / f"**/cfgs/{model_glob}/default/eval/epoch_*/val/*_fttest/result.pkl"), recursive=True))

def build_lines():
    lyft = src_paths("lyft_voxel_rcnn_anchorhead_3f_xyzt_allcls") + src_paths("lyft_voxel_rcnn_centerhead_3f_xyzt_allcls")
    nusc = src_paths("nuscenes_voxel_rcnn_anchorhead_10f_xyzt_allcls") + src_paths("nuscenes_voxel_rcnn_centerhead_10f_xyzt_allcls")
    wctr = src_paths("waymo_pv_rcnn_plusplus_resnet_centerhead_4f_xyzt_allcls")
    print(f"  lyft={len(lyft)} nusc={len(nusc)} waymo_center={len(wctr)} ft_anchor=1", flush=True)
    # weights w_veh,w_ped,w_cyc = source weight (Waymo 3, Lyft 2, nuScenes 1)
    L = lambda paths, w: [f"{p},{w},{w},{w}" for p in paths]
    ft = [f"{FT_ANCHOR},3,3,3"]
    cfgB = ft + L(lyft, 2) + L(nusc, 1)
    cfgA = ft + L(wctr, 3) + L(lyft, 2) + L(nusc, 1)
    return cfgA, cfgB

def fuse(name, lines):
    import yaml
    var = MS3D / "tools/cfgs/target_custom/label_generation/round1_objects" / name
    cfgd = var/"cfgs"; psl = var/"ps_labels"; cfgd.mkdir(parents=True,exist_ok=True); psl.mkdir(parents=True,exist_ok=True)
    ens = cfgd/"ensemble_detections.txt"; ens.write_text("\n".join(lines)+"\n")
    cfg = yaml.load(BASE_PS.read_text(), Loader=yaml.Loader)
    cfg["DETS_TXT"]=str(ens); cfg["SAVE_DIR"]=str(psl); cfg["DATA_CONFIG_PATH"]=str(DATA_CFG)
    cfg["ENSEMBLE_KBF"]["DISCARD"]=[1,1,1]              # preserve FT (1 path) contributions
    cfg["PS_SCORE_TH"]["POS_TH"]=[0.5,0.5,0.4]
    cfg["TRACKING"]["VEH_ALL"]["RUNNING"]["SCORE_TH"]=0.4
    cfg["TRACKING"]["VEH_STATIC"]["RUNNING"]["SCORE_TH"]=0.4
    tf=cfg["TEMPORAL_REFINEMENT"]["TRACK_FILTERING"]
    tf["MIN_NUM_STATIC_VEH_TRACKS"]=3; tf["MIN_NUM_PED_TRACKS"]=3
    tf["MIN_DETS_ABOVE_POS_TH_FOR_TRACKS_VEH_ALL"]=2; tf["MIN_DETS_ABOVE_POS_TH_FOR_TRACKS_VEH_STATIC"]=2; tf["MIN_DETS_ABOVE_POS_TH_FOR_TRACKS_PED"]=2
    ps=cfgd/"ps_config.yaml"; ps.write_text(yaml.dump(cfg,sort_keys=False))
    log=var/"fusion.log"
    stages=[["ensemble_kbf.py","--ps_cfg",str(ps)],
            ["generate_tracks.py","--ps_cfg",str(ps),"--cls_id","1"],
            ["generate_tracks.py","--ps_cfg",str(ps),"--cls_id","1","--static_veh"],
            ["generate_tracks.py","--ps_cfg",str(ps),"--cls_id","2"],
            ["temporal_refinement.py","--ps_cfg",str(ps)]]
    with open(log,"w") as f:
        for st in stages:
            print(f"  [{name}] {st[0]}", flush=True); f.write(f"\n$ {' '.join(st)}\n"); f.flush()
            rc=subprocess.run([MS3D_PY,*st],cwd=str(MS3D/"tools"),stdout=f,stderr=subprocess.STDOUT).returncode
            if rc!=0: print(f"  [{name}] FAILED {st[0]} rc={rc} (see {log})",flush=True); return None
    return psl/"final_ps_dict.pkl"

def score(name, pkl):
    r=runner.evaluate_run(gt_root=GT,pred_format="ms3d_pkl",pred_path=str(pkl),pred_kwargs={"shift_z":2.0},
        classes=("Car",),apply_tracker="simpletrack",
        apply_tracker_kwargs={"override_existing":True,"min_birth_score":0.7,"dist_threshold":4.0},
        tracking_min_pred_score=0.5,model_name=name)
    d=r["detection"]["Car"]; t=r["tracking"].get("Car",{}); iou=d.get("iou",{}); raw=d.get("raw_iou_0.5",{})
    print(f"  {name}: AP@0.5={iou.get('0.50',{}).get('ap'):.3f} AP@0.7={iou.get('0.70',{}).get('ap'):.3f} "
          f"MOTA={t.get('MOTA'):.3f} IDF1={t.get('IDF1'):.3f} IDsw={t.get('ID_switches')} "
          f"Recall={raw.get('recall'):.3f} cov={r.get('frame_coverage'):.3f}", flush=True)

def main():
    cfgA, cfgB = build_lines()
    print("\n=== Config B (5-source: FT-anchor + Lyft + nuScenes) ===", flush=True)
    pb=fuse("ft_ens_B_5src", cfgB)
    if pb: score("FT_ens_B_5src", pb)
    print("\n=== Config A (6-source: + Waymo PVRCNN center) ===", flush=True)
    pa=fuse("ft_ens_A_6src", cfgA)
    if pa: score("FT_ens_A_6src", pa)
    print("\n(reference: FT-anchor alone on test: AP@0.5=0.928 AP@0.7=0.860 MOTA=0.606 IDF1=0.533)", flush=True)
    return 0

if __name__=="__main__":
    sys.exit(main())
