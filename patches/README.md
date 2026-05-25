# Vendored-repo patches

The two upstream repos are gitignored (too large to track). This dir captures
our modifications so the environment is reproducible.

## mmdetection3d
- Upstream commit: 962f0937
- `mmdetection3d.patch` — apply with: `git -C LIDAR_Groundtruth/mmdetection3d apply ../../patches/mmdetection3d.patch`
- (Currently empty — we vendored it unmodified; build via `pip install -e .` in the openmmlab env.)

## MS3D
- Upstream commit: ffed761 (https://github.com/darrenjkt/MS3D)
- `ms3d.patch` — apply with: `git -C LIDAR_Groundtruth/third_party/MS3D apply ../../../patches/ms3d.patch`
- What the patch contains:
  - `/MS3D/` hardcoded Docker paths → our absolute install path, across all .py/.yaml/.sh/.txt
  - `tools/cfgs/dataset_configs/custom_dataset_da.yaml` — DATA_PATH set to our Boreas dataset
  - `tools/cfgs/target_custom/label_generation/round1/cfgs/ps_config.yaml` — tuned thresholds
    (DISCARD, POS_TH, tracker MAX_AGE/MIN_HITS)
  - `tools/cfgs/target_custom/label_generation/round1/cfgs/ensemble_detections.txt` — our 36-path ensemble list
- New (untracked) files we added under MS3D — see `ms3d_new_files.txt`:
  - `model_zoo/` — symlinks to weights + config copies
  - intermediate `ps_labels/` outputs (also gitignored as *.pkl)

## Environment
- `openmmlab` conda env — runs mmdetection3d + our lidar_gt package
- `ms3d` conda env — runs MS3D (PyTorch 1.8.1+cu111, spconv-cu111, OpenPCDet pcdet, mot_3d tracker)

## pyboreas (vendored, gitignored)
- Upstream: https://github.com/utiasASRL/pyboreas
- Reproduce: `git clone https://github.com/utiasASRL/pyboreas LIDAR_Groundtruth/third_party/pyboreas`
  then `pip install -e LIDAR_Groundtruth/third_party/pyboreas` into the env running `lidar_gt`.
- Used as the canonical backend for data loading, bounding-box geometry/rendering,
  and detection (KITTI-style 3D mAP) eval. Fixes the historical yaw-sign bug by
  using pyboreas's box construction.
