"""Approach A: run the fine-tuned PV-RCNN++ test predictions through MS3D's
tracking pipeline (ensemble_kbf -> generate_tracks -> temporal_refinement),
on the held-out TEST clips (correct pyboreas poses), then score.

Compares MS3D tracking vs our post-hoc SimpleTrack on the SAME FT detections.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

MS3D = Path("/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D")
MS3D_PY = "/home/exi/miniconda3/envs/ms3d/bin/python"
FT_RESULT = MS3D / "output/target_custom/boreas_finetune_pv_rcnn_plusplus_anchorhead_4f/finetune_ep12_testsplit/eval/epoch_12/test/default/result.pkl"
VARIANT = MS3D / "tools/cfgs/target_custom/label_generation/round1_objects/ft_ep12_mstrack"
DATA_CFG = MS3D / "tools/cfgs/dataset_configs/custom_dataset_da_finetune_test.yaml"
BASE_PS = MS3D / "tools/cfgs/target_custom/label_generation/round1_objects/ms3d_plus/cfgs/ps_config.yaml"


def main():
    cfg_dir = VARIANT / "cfgs"; ps_labels = VARIANT / "ps_labels"
    cfg_dir.mkdir(parents=True, exist_ok=True); ps_labels.mkdir(parents=True, exist_ok=True)

    # ensemble_detections.txt: single source = FT test result.pkl, weights 1/1/1
    ens_txt = cfg_dir / "ensemble_detections.txt"
    ens_txt.write_text(f"{FT_RESULT},1,1,1\n")
    print(f"[A] ensemble_detections -> {ens_txt}", flush=True)

    # ps_config: clone ms3d_plus, repoint paths AND lower thresholds to match the
    # fine-tuned single detector's score distribution (p50=0.66, 28% >=0.8).
    # MS3D defaults (POS_TH=0.8, MIN_DETS_ABOVE_POS_TH=4, MIN_NUM_*_TRACKS=10) are
    # tuned for the 36-path ensemble + long sequences and filter almost everything
    # for a single FT detector on short test clips.
    import yaml
    cfg = yaml.load(BASE_PS.read_text(), Loader=yaml.Loader)
    cfg["DETS_TXT"] = str(ens_txt)
    cfg["SAVE_DIR"] = str(ps_labels)
    cfg["DATA_CONFIG_PATH"] = str(DATA_CFG)
    # Single source -> every box has only 1 detector vote. Default DISCARD=[4,4,2]
    # (require >=4 votes) wipes everything out. Keep boxes with >=1 vote.
    cfg["ENSEMBLE_KBF"]["DISCARD"] = [1, 1, 1]
    cfg["PS_SCORE_TH"]["POS_TH"] = [0.5, 0.5, 0.4]
    cfg["TRACKING"]["VEH_ALL"]["RUNNING"]["SCORE_TH"] = 0.4
    cfg["TRACKING"]["VEH_STATIC"]["RUNNING"]["SCORE_TH"] = 0.4
    tf = cfg["TEMPORAL_REFINEMENT"]["TRACK_FILTERING"]
    tf["MIN_NUM_STATIC_VEH_TRACKS"] = 3
    tf["MIN_NUM_PED_TRACKS"] = 3
    tf["MIN_DETS_ABOVE_POS_TH_FOR_TRACKS_VEH_ALL"] = 2
    tf["MIN_DETS_ABOVE_POS_TH_FOR_TRACKS_VEH_STATIC"] = 2
    tf["MIN_DETS_ABOVE_POS_TH_FOR_TRACKS_PED"] = 2
    ps_cfg = cfg_dir / "ps_config.yaml"
    ps_cfg.write_text(yaml.dump(cfg, sort_keys=False))
    print(f"[A] ps_config -> {ps_cfg} (lowered thresholds for FT detector)", flush=True)

    stages = [
        ["ensemble_kbf.py", "--ps_cfg", str(ps_cfg)],
        ["generate_tracks.py", "--ps_cfg", str(ps_cfg), "--cls_id", "1"],
        ["generate_tracks.py", "--ps_cfg", str(ps_cfg), "--cls_id", "1", "--static_veh"],
        ["generate_tracks.py", "--ps_cfg", str(ps_cfg), "--cls_id", "2"],
        ["temporal_refinement.py", "--ps_cfg", str(ps_cfg)],
    ]
    log = VARIANT / "fusion.log"
    with open(log, "w") as f:
        for st in stages:
            print(f"[A] running {st[0]} ...", flush=True)
            f.write(f"\n$ {' '.join(st)}\n"); f.flush()
            rc = subprocess.run([MS3D_PY, *st], cwd=str(MS3D / "tools"),
                                stdout=f, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                print(f"[A] STAGE FAILED rc={rc}: {st[0]} (see {log})", flush=True)
                return 1
    final = ps_labels / "final_ps_dict.pkl"
    print(f"[A] DONE -> {final} (exists={final.is_file()})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
