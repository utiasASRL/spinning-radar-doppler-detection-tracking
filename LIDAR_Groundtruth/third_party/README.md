# Third-party code and model files

The labelling pipeline calls four external repos. All four are git submodules of
this repo; none of their code is copied here.

| Folder | Role | Conda env | Source | Changes |
|---|---|---|---|---|
| `MS3D` | detection (OpenPCDet `pcdet`), KBF fusion, tracking, temporal refinement | `ms3d` | our fork [Epic-Eric/MS3D](https://github.com/Epic-Eric/MS3D) of [darrenjkt/MS3D](https://github.com/darrenjkt/MS3D) | one commit on top of upstream `ffed761` |
| `MCTrack` | offline post-fusion tracker (track ids, velocity) | `mctrack` | our fork [Epic-Eric/MCTrack](https://github.com/Epic-Eric/MCTrack) of [megvii-research/MCTrack](https://github.com/megvii-research/MCTrack) | one commit on top of upstream `a648ee2` |
| `pyboreas` | Boreas data loading, box geometry, 3D mAP | `ms3d` | [utiasASRL/pyboreas](https://github.com/utiasASRL/pyboreas) | none (upstream `ae3b549`) |
| `ct_track` | continuous-time trajectory refinement | `ms3d` | [utiasASRL/ct_track](https://github.com/utiasASRL/ct_track) | none (upstream `b0b186b`) |

The exact commit of each submodule is whatever this repo pins: `git submodule status`.

## 1. Get the code

```bash
git clone --recursive <this repo>
# or, in an existing clone:
git submodule update --init --recursive
```

ct_track has a submodule of its own, `external/pysteam`, which it lists with an SSH
address. Without an SSH key registered on GitHub that one step fails ("Permission
denied (publickey)") while everything else is cloned. Fetch it over HTTPS instead:

```bash
git -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init --recursive
```

The same `-c ...` option can be given to `git clone --recursive` directly.

## 2. Install

`lidar_gt` runs in the `ms3d` env and shells out to MS3D's tools with the same
interpreter. MCTrack runs in its own `mctrack` env; `lidar_gt` never imports it
(`mctrack_runner.py` adds `mctrack.root` to `sys.path`), so it needs no install step
beyond its requirements.

```bash
# ms3d env — follow MS3D/docs/INSTALL.md for torch / spconv / CUDA first
cd LIDAR_Groundtruth/third_party/MS3D && python setup.py develop      # builds the pcdet CUDA ops
cd tracker && pip install -e . && cd ../../../..
pip install -e LIDAR_Groundtruth/third_party/pyboreas
(cd LIDAR_Groundtruth/third_party/ct_track && pip install -r requirements.txt)   # ct_track + its pinned pysteam
pip install -e LIDAR_Groundtruth/src

# mctrack env
pip install -r LIDAR_Groundtruth/third_party/MCTrack/requirements.txt
```

## 3. Model files

The pipeline loads six files from inside the MS3D checkout. None of them is in any
repository, and none can be downloaded without asking: all six derive from the
Waymo Open Dataset.

**a. Waymo pre-trained PV-RCNN++ (2 configs + 2 checkpoints), from the MS3D author.**
MS3D does not publish its Waymo models because of the
[Waymo Dataset License Agreement](https://waymo.com/open/terms/). Follow the
instructions in the [MS3D README](https://github.com/darrenjkt/MS3D#pre-trained-model-zoo):
email the author (darrenjktsai@gmail.com) with your name, institute, a screenshot of
your Waymo dataset registration confirmation mail and your intended usage. You will
receive a model-zoo folder. Point the installer at its `waymo` sub-folder:

```bash
python -m lidar_gt.model_zoo install /path/to/model_zoo/waymo
```

This checks each file's SHA-256 and copies the four the pipeline uses to
`MS3D/model_zoo/waymo_pretrained/` under the names the configs expect. It never
overwrites an existing file that differs.

**b. Our Boreas fine-tuned checkpoints (2 files), from us.**
The two detectors the pipeline actually runs are those Waymo models fine-tuned on
Boreas, so the same license applies and we do not provide links to them. If you
would like to have them, please send an email to ericx.xie@mail.utoronto.ca with
your name, institute, a screenshot of your Waymo dataset registration confirmation
mail and your intended usage. We are not allowed to share the checkpoints if they
will be used for any profit-oriented activities. Put the two files at

```
MS3D/output/target_custom/boreas_gtft_v3_rot45_pv_rcnn_plusplus_anchorhead_4f/gtft_v3_rot45/ckpt/checkpoint_epoch_10.pth
MS3D/output/target_custom/boreas_gtft_v3_rot45_pv_rcnn_plusplus_centerhead_4f/gtft_v3_rot45/ckpt/checkpoint_epoch_10.pth
```

Alternatively, reproduce them from the Waymo checkpoints in (a) with the recipe in
the main README ("Fine-tuned heads").

**c. Verify.**

```bash
python -m lidar_gt.model_zoo check      # "all 6 model files present and verified"
```

At inference each fine-tuned checkpoint is loaded with the *Waymo* head config from
(a); the fine-tune configs in `configs/finetune/` are only needed to re-train.

## 4. What our forks change

**MS3D** (6 files, upstream `ffed761` → fork):

| File | Change |
|---|---|
| `pcdet/utils/compatibility_utils.py` | The target dataset configs are resolved relative to the checkout. Upstream hardcodes its Docker path `/MS3D/tools/cfgs/...`. |
| `tools/cfgs/dataset_configs/custom_dataset_da.yaml` | Boreas values: `SHIFT_COOR [0, 0, 2.05]` (upstream 1.8) and `DATA_PATH ../data/boreas`. |
| `pcdet/datasets/custom/custom_dataset.py` | Point-cloud extension inferred from the file name (we store `.npy`); a `USE_GT_LABELS` path that reads ground-truth boxes for supervised fine-tuning; `evaluation` returns instead of raising when no KITTI metric is requested. |
| `pcdet/utils/box_fusion_utils.py` | KBF skips a frame with no detections. Upstream raises `IndexError`. |
| `tools/train.py`, `tools/train_utils/train_utils.py` | Optional per-epoch validation loss (`--val_loss`), used when fine-tuning. |

**MCTrack** (1 file, upstream `a648ee2` → fork):

| File | Change |
|---|---|
| `tracker/trajectory.py` | `Trajectory.filtering` skips interpolation for a gap at the very start of a track. Upstream raises `TypeError` there during offline post-processing. |

Both are regression-tested in `tests/test_third_party.py`.

## 5. Settings specific to our set-up

Change these when the sensor, vehicle or machine differs from ours.

| Setting | Where | Our value | Meaning |
|---|---|---|---|
| `SHIFT_COOR` z | `MS3D/tools/cfgs/dataset_configs/custom_dataset_da.yaml` (used by detection) **and** `fusion.shift_coor` in every `configs/*/*_ms3d.yaml` (used by fusion) | 2.05 | Height of the lidar above the ground, in metres. The two must be equal; a test enforces it. |
| `POINT_CLOUD_RANGE` | same MS3D file, and `export.crop_range_m` in our configs | ±75.2 m | Detector input range. Labels outside it are cropped. |
| `data.rotate_deg` | `configs/*/*_ms3d.yaml` | 42.5 | Rotation that aligns the Boreas lidar frame with the vehicle's forward axis before detection. |
| `data.ego_rect` | `configs/*/*_ms3d.yaml` | `[-1.37, 0.63, -0.64, 3.62]` | Footprint of our vehicle in the rotated frame; boxes centred inside it are dropped. |
| Data and output paths | `data.root`, `dataset.workdir`, `fusion.save_dir`, `export.dir`, `transfer.dir` in our configs; `DATA_PATH` in `configs/finetune/*_dataset.yaml` | under `/raid/exi/...` | Absolute paths on our machine. |
| Interpreters | `ms3d.python`, `mctrack.python`, `export.python`, `transfer.video_python` | `/home/exi/miniconda3/envs/<env>/bin/python` | One per conda env. |
| `detect.gpus` | `configs/*/*_ms3d.yaml` | `[0, 1, 3]` | GPU ids used for the detection sweep. |
| Refinement score cutoffs | `ct_track/src/ct_track/config/mctrack.yaml` (`min_load_score`) and `optimization.yaml` (`refine_score.min_refined_score`) | 0.5 and 0.8 | Boxes at or above the first enter the trajectory fit; tracks below the second are dropped after it. These are ct_track's own defaults at the pinned commit. |

`DATA_PATH ../data/boreas` in the MS3D dataset config is only a placeholder: the
pipeline passes the real path for each sequence on the command line and symlinks the
dataset into `MS3D/data/<sequence>`.
