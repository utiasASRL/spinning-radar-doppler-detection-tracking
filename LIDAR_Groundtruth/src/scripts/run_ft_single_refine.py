"""Single-model MS3D *offline temporal refinement* on the fine-tuned PV-RCNN++.

Goal: reduce ID switches vs online SimpleTrack by using MS3D's forward+backward
KBF tracking + interpolation/smoothing, WITHOUT the multi-source track-filtering
that collapsed recall in the ensemble. One source (FT), filtering disabled.

Pipeline (on the 5 held-out test clips, ft_testonly workdir):
  ensemble_kbf (DISCARD=1, pass-through) -> generate_tracks (cls1/cls1-static/cls2)
  -> temporal_refinement (TRACK_FILTERING MIN_*=1 -> delete nothing).

Outputs in SAVE_DIR: tracks_world_veh_all.pkl / _veh_static.pkl / _ped.pkl carry
NATIVE track IDs; final_ps_dict.pkl carries the smoothed/interpolated boxes
(no IDs). Scored separately by score_ft_single_refine.py.
"""
from __future__ import annotations
import subprocess, sys
from pathlib import Path
import yaml

MS3D = Path("/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D")
MS3D_PY = "/home/exi/miniconda3/envs/ms3d/bin/python"
DATA_CFG = MS3D / "tools/cfgs/dataset_configs/custom_dataset_da_finetune_test.yaml"
BASE_PS = MS3D / "tools/cfgs/target_custom/label_generation/round1_objects/ms3d_plus/cfgs/ps_config.yaml"
FT_ANCHOR = "/raid/exi/eval/boreas_objects_v1/_debug/ft_anchor_test_zshift2.pkl"  # z+2 SHIFT_COOR fix
NAME = "ft_single_refine_zfix"


def main():
    var = MS3D / "tools/cfgs/target_custom/label_generation/round1_objects" / NAME
    cfgd = var / "cfgs"; psl = var / "ps_labels"
    cfgd.mkdir(parents=True, exist_ok=True); psl.mkdir(parents=True, exist_ok=True)

    ens = cfgd / "ensemble_detections.txt"
    ens.write_text(f"{FT_ANCHOR},1,1,1\n")           # single source

    cfg = yaml.load(BASE_PS.read_text(), Loader=yaml.Loader)
    cfg["DETS_TXT"] = str(ens); cfg["SAVE_DIR"] = str(psl); cfg["DATA_CONFIG_PATH"] = str(DATA_CFG)
    cfg["ENSEMBLE_KBF"]["DISCARD"] = [1, 1, 1]        # single source -> pass-through
    cfg["PS_SCORE_TH"]["POS_TH"] = [0.5, 0.5, 0.4]    # FT median 0.66, keeps most
    cfg["TRACKING"]["VEH_ALL"]["RUNNING"]["SCORE_TH"] = 0.3
    cfg["TRACKING"]["VEH_STATIC"]["RUNNING"]["SCORE_TH"] = 0.3
    # Disable track-filtering: keep every track (this is what collapsed recall before)
    tf = cfg["TEMPORAL_REFINEMENT"]["TRACK_FILTERING"]
    tf["MIN_NUM_STATIC_VEH_TRACKS"] = 1
    tf["MIN_NUM_PED_TRACKS"] = 1
    tf["MIN_DETS_ABOVE_POS_TH_FOR_TRACKS_VEH_ALL"] = 1
    tf["MIN_DETS_ABOVE_POS_TH_FOR_TRACKS_VEH_STATIC"] = 1
    tf["MIN_DETS_ABOVE_POS_TH_FOR_TRACKS_PED"] = 1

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
            rc = subprocess.run([MS3D_PY, *st], cwd=str(MS3D / "tools"),
                                stdout=f, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                print(f"  [{NAME}] FAILED {st[0]} rc={rc} (see {log})", flush=True)
                return 1
    print(f"\n[{NAME}] DONE. tracks + final_ps_dict in {psl}", flush=True)
    print("(score with: python -m scripts.score_ft_single_refine)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
