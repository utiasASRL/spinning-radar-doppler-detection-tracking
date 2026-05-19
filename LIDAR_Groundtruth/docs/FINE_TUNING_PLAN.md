# Fine-tuning plan: PV-RCNN++, SimpleTrack, DetZero on Boreas

Three different optimisation surfaces. Each has a very different cost/benefit
profile. This doc has the **research findings** grounded in our actual repo +
the upstream tooling, plus a **plan** with concrete commands and estimated
compute.

Background: we have `boreas-objects-v1` with **~5000 labelled frames** (split
across 37 short clips totalling about 20 minutes of driving, 2160 of those
held back as a test-only set with no public labels). For in-house fine-tuning
we'd use ~4000 labelled frames for train and ~1000 for val.

Best zero-shot baseline so far: `waymo_pvrcnn_plusplus_anchor_s4` at AP@0.5 =
0.86 / IDF1 = 0.65. Fine-tuning closes the cross-domain gap (Waymo 64-beam →
Boreas 128-beam in Toronto winter), which is the dominant source of error.

---

## 1. Fine-tune PV-RCNN++ on Boreas (biggest expected lever)

### Why
PV-RCNN++ pretrained on Waymo, applied zero-shot to Boreas, already hits
86% AP@0.5. The remaining error is mostly cross-domain (sensor density,
weather, label-distribution drift). Fine-tuning typically closes 30–70% of
the cross-domain gap when the target dataset is small but well-labelled.

### What infrastructure already exists
The repo's `third_party/MS3D/` IS an extended OpenPCDet, with PV-RCNN++
configs and the full training stack already wired:
- Train entry: `third_party/MS3D/tools/train.py`
- Test entry: `third_party/MS3D/tools/test.py` (we already use this for inference)
- PV-RCNN++ config: `tools/cfgs/waymo_models/uda_pv_rcnn_plusplus_resnet_anchorhead.yaml`
- Boreas-shaped dataset config: `tools/cfgs/dataset_configs/custom_dataset_da.yaml`
- Pretrained weights: `weights/ms3d/waymo_uda_pv_rcnn_plusplus_resnet_anchorhead_4xyzt_allcls.pth`

MS3D's own docs (`docs/AUTO_LABEL_YOUR_DATA.md`) describe the self-training
loop. We can short-circuit it by using REAL labels instead of pseudo-labels.

### Plan
1. **Convert boreas-objects-v1 to MS3D `custom_dataset` with GT annotations**
   embedded. Our existing converter (`lidar_gt/adapters/ms3d_data.py`)
   writes empty `annos` — extend to take the GT label files and emit
   `annos={'name': [...], 'gt_boxes_lidar': [...]}` per frame.

2. **Split**: 80/20 train/val (by clip, not by frame, to avoid temporal
   leakage). Write `ImageSets/train.txt` (~30 clips), `val.txt` (~7 clips).

3. **Fine-tune config**: clone
   `tools/cfgs/waymo_models/uda_pv_rcnn_plusplus_resnet_anchorhead.yaml` →
   `boreas_finetune_pv_rcnn_plusplus.yaml`. Adjust:
   - `DATA_CONFIG_TAR: custom_dataset_da.yaml` (already points at our data)
   - `OPTIMIZATION: LR=1e-4` (low — fine-tune, not from scratch),
     `NUM_EPOCHS=10` initially, `BATCH_SIZE_PER_GPU=2`
   - Start from pretrained `.pth` via `--pretrained_model`.

4. **Training command** (single GPU):
   ```bash
   cd third_party/MS3D/tools
   CUDA_VISIBLE_DEVICES=0 ~/miniconda3/envs/ms3d/bin/python train.py \
     --cfg_file cfgs/target_custom/boreas_finetune_pv_rcnn_plusplus.yaml \
     --pretrained_model ../model_zoo/waymo_pretrained/waymo_pv_rcnn_plusplus_resnet_anchorhead_4f_xyzt_allcls.pth \
     --batch_size 2 --epochs 10 --extra_tag boreas_finetune_v1
   ```

5. **Evaluate** the fine-tuned checkpoint with `test.py` against the val
   split (boreas-objects-v1 fine-tune val clips). Then re-score in our
   eval harness.

### Expected cost
- Disk: ~5k frames × 6-feat × 200k pts = ~25 GB of preprocessed cache (one-time).
- Per-epoch: ~30-45 min on a V100 for ~4000 train frames at batch=2.
- 10 epochs: **5–8 GPU-hours** total.

### Expected lift
- Baseline pretrained: AP@0.5 = 0.86.
- Reasonable fine-tune target: **AP@0.5 ≈ 0.92–0.94**, AP@0.7 ≈ 0.78–0.82.
- Bigger lift at long range (50–75 m): the part of the scene most sensor-
  specific. Could see +10–15 points in AP@50-75m.

### Risk
- Overfitting on ~4000 frames is real. Mitigations: low LR, early stopping
  on val mAP, strong augmentation (random flip, rotation, scaling — already
  in the OpenPCDet config).
- Catastrophic forgetting: fine-tuning may HURT generalisation to other
  sensors. Doesn't matter for our radar-label use case but worth noting.

---

## 2. SimpleTrack hyperparameter tune on Boreas

### Why
SimpleTrack has **no learnable parameters** — it's heuristic association +
constant-velocity Kalman filter. Its 7 knobs (per class) are currently set
to Waymo-paper defaults, which I showed earlier are too aggressive for
Boreas's lower-recall cross-domain detectors. Tuning is cheap and
high-leverage.

### What infrastructure already exists
- The parameter sweeper we already built: `lidar_gt/evaluate/sweep.py`
- The MS3D fusion driver: `scripts/run_ms3d_fusion_objects.py`
- The eval harness — gives us per-config scores in ~30s once predictions land.

### Plan
1. **Choose the optimisation target.** Single scalar: maximise
   `0.5 * IDF1 + 0.3 * AP@0.5 - 0.1 * IDsw_normalised - 0.1 * frag_normalised`.
   (Adjust weights based on radar-trainer priority — IDF1-heavy if track
   identity matters most.)

2. **Lock the detector + post-hoc tracker pipeline** to one configuration
   (e.g. ms3d_plus's KBF fused detections → SimpleTrack), so the only
   variable is the SimpleTrack yaml.

3. **Sweep grid** — 7 hyperparameters, sampled coarsely first:
   - `MAX_AGE_SINCE_UPDATE`: {3, 5, 8, 12, 20} — current 5 is aggressive
   - `MIN_HITS_TO_BIRTH`: {1, 2, 3} — current 1 lets every det birth a track
   - `MAX_REDUNDANCY_AGE`: {2, 4, 8, 12} — current 3 → tracks die during
     truck-occlusions
   - `ASSO`: {`giou`, `iou_2d`}
   - `ASSO_TH`: {0.5, 0.7, 1.0}
   - KF process noise Q: {1, 5, 15} (covers under- and over-estimation)
   - KF measurement noise R: {0.1, 0.3, 0.5}

   Cartesian product is too large (5×3×4×2×3×3×3 = 6480 combos). Coarse-
   to-fine: first run a Latin-Hypercube sample of ~50 random points across
   the full grid; pick the best, then sweep a tight 3×3 grid around it
   (~20 more points).

4. **Use `sweep.py`** with `auto-eval` to plumb everything together:
   ```yaml
   # sweep_simpletrack.yaml
   base_config: third_party/MS3D/tools/cfgs/target_custom/label_generation/round1_objects/ms3d_plus/cfgs/ps_config.yaml
   output_dir: /raid/exi/sweeps/simpletrack_tune/
   output_pkl: ps_labels/final_ps_dict.pkl
   output_dir_field: SAVE_DIR
   pre_stage:
     - source: ...round1_objects/ms3d_plus/ps_labels/initial_pseudo_labels.pkl
       target: initial_pseudo_labels.pkl
   pred_format: ms3d_pkl
   group: sweep-simpletrack
   shift_z: 2.0
   pipeline:
     cwd: third_party/MS3D/tools
     commands:
       - [~/miniconda3/envs/ms3d/bin/python, generate_tracks.py, --ps_cfg, $CFG, --cls_id, "1"]
       - [~/miniconda3/envs/ms3d/bin/python, generate_tracks.py, --ps_cfg, $CFG, --cls_id, "1", --static_veh]
       - [~/miniconda3/envs/ms3d/bin/python, generate_tracks.py, --ps_cfg, $CFG, --cls_id, "2"]
       - [~/miniconda3/envs/ms3d/bin/python, temporal_refinement.py, --ps_cfg, $CFG]
   sweep:
     - dim: TRACKING.VEH_ALL.RUNNING.MAX_AGE_SINCE_UPDATE
       values: [3, 5, 8, 12, 20]
     - dim: TRACKING.VEH_ALL.RUNNING.MIN_HITS_TO_BIRTH
       values: [1, 2, 3]
     - dim: TRACKING.VEH_ALL.REDUNDANCY.MAX_REDUNDANCY_AGE
       values: [2, 4, 8, 12]
   ```
   Pre-stages `initial_pseudo_labels.pkl` so kbf isn't re-run — each combo
   is just generate_tracks + temporal_refinement (~10 min CPU).

### Expected cost
- Per combo: ~10 min CPU (skip kbf).
- Coarse pass (50 combos): ~8 CPU-hours, ~2 hours wall on 4 parallel.
- Fine pass (20 combos): ~3 wall hours on 4 parallel.
- **Total: ~5 wall hours.**

### Expected lift
- Current ms3d_plus_baseline: IDF1 = 0.66, IDsw = 428, track_recall_50 = 0.97.
- Realistic target: **IDF1 = 0.73–0.78**, IDsw ↓ to ~200, track_recall_50 stable.
- AP unchanged (tracker doesn't affect detection metric).

### Risk
- Sweeps optimise for a single scalar — easy to over-fit on metric weights.
  Mitigation: hold out a chunk of labelled frames as the validation set,
  not used in the sweep optimisation.

---

## 3. Fine-tune DetZero refiner on Boreas (highest effort)

### Why
DetZero's refiner (GRM + PRM + CRM) is the only **learnable** post-process
in our pipeline. The Waymo-trained refiner is what task.md said "made things
worse" on Boreas. Fine-tuning on Boreas pairs could rescue the refiner —
it's the right tool (handles long-range trajectory smoothing) used with
the wrong weights.

### What infrastructure already exists
- DetZero clone: `third_party/DetZero/`
- Train entry: `third_party/DetZero/refining/tools/train.py`
- Three sub-models with configs at `refining/tools/cfgs/ref_model_cfgs/`:
  `vehicle_grm_model.yaml`, `vehicle_prm_model.yaml`, `vehicle_crm_model.yaml`
- Object-data prep script: `third_party/DetZero/daemon/prepare_object_data.py`
  (Waymo-specific; needs Boreas adaptation)
- Per their README: requires A100 or device with >32 GB GPU memory (V100s
  may need batch size reduction).

### The harder bit: object-data preparation
DetZero training operates on **per-object pairs**: for each tracked object,
they need (predicted boxes per frame, GT boxes per frame, cropped lidar
points per frame, matched flag). The Waymo daemon script does this. We'd
need an analogous Boreas object-data builder:

1. Run a detector + tracker on boreas-objects-v1 train clips → predicted
   tracklets (we already have these for ms3d_plus and pvrcnn++ anchor).
2. For each predicted tracklet, run greedy IoU/distance matching against
   the GT tracklets (uuid-stable). Mark frames as `matched` (TP) or not.
3. Crop world-frame points around each tracklet's boxes (already done in
   `lidar_gt/postprocess/boreas_to_detzero.py`).
4. Save in the same per-class per-seq pkl format DetZero refiner expects.

### Plan
1. **Object-data prep** — extend our existing `boreas_to_detzero.py` to
   include `gt_boxes_global` (from boreas-objects-v1 labels matched to
   the predicted tracklet) and `matched`/`matched_tracklet` flags.
   Output: `data/boreas_objects/refining/{Vehicle,Pedestrian}/<seq>.pkl`
   following DetZero's schema.

2. **Boreas refiner configs**: clone existing
   `cfgs/ref_dataset_cfgs/boreas_dztrack_grm_dataset.yaml` (already exists
   for the working slice). Point at the new boreas-objects-v1 object data.

3. **Train GRM** (geometry refiner, easiest, smallest model):
   ```bash
   cd third_party/DetZero/refining/tools
   python train.py --cfg_file cfgs/ref_model_cfgs/vehicle_grm_model.yaml \
     --extra_tag boreas_objects_ft \
     --pretrained_model <path_to_waymo_grm.pth>
   ```

4. **Train PRM** same way.

5. **Generate IoU GT for CRM** (uses GRM+PRM outputs on the train set —
   they need ranking labels for the confidence head):
   ```bash
   cd third_party/DetZero/daemon
   python generate_iou_gt.py --class_name Vehicle \
     --geo_path <grm_results> --pos_path <prm_results>
   ```

6. **Train CRM** with the IoU labels.

7. **Inference + combine**: run all three on val set; `combine_output.py`
   merges them into final boxes.

### Expected cost
- Object-data prep: 1-2 days of code (adapter has lots of moving parts).
- GRM training: ~4 hours per epoch on V100, 10 epochs → ~40 hours.
- PRM training: similar.
- CRM training: smaller, ~10 hours.
- **Total: ~3-4 GPU-days plus 1-2 dev-days for the adapter.**

### Expected lift
- DetZero refiner on Waymo: +12 mAPH L2 over CenterPoint baseline.
- Cross-domain (no fine-tune): made things worse (per task.md).
- After fine-tune: probably **+3 to +6 points on AP@0.7** (tighter boxes),
  modest improvement on AP@0.5. Smooths velocities → could boost MOTA by
  ~5 points.

### Risk (highest of the three)
- DetZero CUDA op compilation may break on V100 (it was tested on A100).
- Object-data prep correctness is fiddly; one wrong field and training
  produces nonsense.
- 3 sub-models compound errors.
- Compute is significant — wouldn't start without confirming the simpler
  PV-RCNN++ fine-tune already delivers most of the gain.

---

## Recommended sequencing

If we only have time for one, do **(1) PV-RCNN++ fine-tune**: biggest expected
lift, most contained scope, infrastructure already in place. The result is
both a stronger standalone detector AND a stronger source for the MS3D
ensemble.

If we have time for two, add **(2) SimpleTrack tune**: cheap, fast,
addresses the specific "flicker" pain point. Could be running in parallel
with (1).

(3) DetZero fine-tune is the riskiest by far and only worth it after
(1)+(2) have measured the remaining gap. If pvrcnn++ + tuned SimpleTrack
already hits ~92% AP@0.5 and 75% IDF1, refining isn't the bottleneck and
DetZero is not the right next investment.
