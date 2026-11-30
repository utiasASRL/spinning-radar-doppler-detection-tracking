# RADAR_Detection

Radar object detection and tracking on Boreas-RT, trained on the labels produced by
the lidar labelling pipeline in [`../LIDAR_Groundtruth`](../LIDAR_Groundtruth). The
package is `radar_det`. It covers three things:

- **Detection.** Two multi-frame radar detectors, RaFD and SIRA, reimplemented from
  their papers (`third_party/RaFD`, `third_party/SIRA`) and trained on Boreas-RT.
- **Doppler undistortion.** Removing the ego-motion Doppler shift from each radar
  scan before the bird's-eye-view image is rendered, using either ground-truth or
  radar-estimated ego velocity.
- **Tracking with a Doppler velocity prior.** MCTrack over radar detections, with
  each track's initial velocity estimated from the Doppler signature of one scan.

---

## 1. Pipeline

Every command runs from the repo root. Detection takes one YAML config; tracking
works on the CSV files detection writes.

| # | Step | Command | Output |
|---|------|---------|--------|
| 1 | Labels | `python -m lidar_gt.cli transfer` (labelling pipeline) | `<seq>_radar.csv`, radar-frame boxes with track ids and velocities |
| 2 | Doppler measurements | `python -m radar_det.cli doppler_csv --radar-dir <seq>/radar --out <seq>/media/doppler_velocities.csv` | per-azimuth Doppler velocities, needed only for radar-estimated ego velocity |
| 3 | Train | `python -m radar_det.cli train --config <cfg> [--resume]` | `epoch_XX.pt`, `last.pt`, `best.pt`, `loss_curve.png` in `train.out_dir` |
| 4 | Evaluate | `python -m radar_det.cli eval --config <cfg> --ckpt <ckpt> [--dump-csv <prefix>]` | AP at IoU 0.3 / 0.5 / 0.7 on the validation and test routes; with `--dump-csv`, every detection in `<prefix>_<split>.csv` |
| 5 | Velocity prior | `python -m radar_det.track.annotate_doppler --dets <dets.csv> --out <dets_vel.csv> --data-root <root> [--ego-source doppler]` | the same CSV with `vx, vy` columns |
| 6 | Track | `python -m radar_det.track.mctrack_radar --dets <csv> --seq <seq> --out <tracks.csv> --data-root <root> [--seed-velocity]` | tracked boxes in the label CSV's schema |
| 7 | Score tracking | `python -m radar_det.eval.tracking --pred <tracks.csv> --gt <seq>_radar.csv [--out <json>]` | MOTA, IDF1, MOTP, identity switches, fragmentations and velocity MAE |

- **Training on several GPUs:** launch step 3 under `torchrun`; the trainer then uses
  one process per GPU.
- **Doppler prior on or off:** without `--seed-velocity` every track starts at zero
  velocity, which is the baseline. With it, MCTrack takes the `vx, vy` columns as the
  initial velocity. Boxes for which step 5 finds no estimate keep zero.
- **Videos:** `radar_det.cli video` (lidar and radar side by side, with labels and
  optionally a checkpoint's detections), `radar_det.cli transfer_video` (the transferred
  labels on both sensors) and `python -m radar_det.viz.tracking_video` (labels
  against tracks).

---

## 2. Configs

No config inherits from another; each file is complete.

```
configs/
  rafd_zfull_b4_pre_nowd.yaml       RaFD, raw radar image
  rafd_zfull_b4_egodopp.yaml        RaFD, ego-Doppler removed with ground-truth ego velocity
  rafd_zfull_b4_egodopp_est.yaml    RaFD, ego-Doppler removed with radar-estimated ego velocity
  sira_zfull_b4_nowd.yaml           SIRA, raw radar image
  sira_zfull_b4_egodopp_gt.yaml     SIRA, ground-truth ego velocity
  sira_zfull_b4_egodopp_est.yaml    SIRA, radar-estimated ego velocity
  <each of the six>_s43.yaml, _s44.yaml     seed replicas (seed 42 is the plain file)
  rafd_zother3_egodopp_est.yaml     evaluation only: the freeway, industrial and tunnel routes
  sira_zother3_egodopp_est.yaml
  mctrack_radar.yaml                MCTrack settings for the 4 Hz radar
  video/testroute_<area>.yaml       one per test route, for `radar_det.cli video`
```

- **Data.** The six training configs use 28 routes. Whole routes are held out: one
  validation and one test route per area (regional, skyway, suburbs, urban).
- **What the three conditions change.** Only `data.remove_doppler` and
  `data.remove_doppler_velocity`. Seed replicas change only the seed and stop after the
  epoch that is evaluated (RaFD epoch 5, SIRA epoch 3, counting from 0).
- **Paths.** The training configs read `${RADAR_DATA_ROOT}` (one folder per route with
  `radar/` and `calib/`, plus `labels/<seq>.csv`) and `${RADAR_OUT_DIR}` from the
  environment. The `zother3` and `video` configs hold absolute paths of the machine
  they were run on.
- **Ground-truth ego velocity.** With `data.full_clip: true` it is read from the
  route's pose data. Without pose data, provide `${RADAR_DATA_ROOT}/velocity/<seq>.csv`
  with the columns of `VELOCITY_CSV_HEADER` in `data/radar.py`.
- **Tracker config.** `mctrack_radar.yaml` is the lidar labelling config with three
  values rescaled from 10 Hz to 4 Hz. MCTrack takes its time step from `FRAME_RATE`
  alone, so this value must match the sensor.

---

## 3. Layout

```
src/radar_det/
  cli.py        train / eval / viz / video / doppler_csv / transfer_video
  data/         radar scans to BEV images, label readers, dataset, augmentation
  models/       detector interface and one wrapper per model (rafd_det, sira_det,
                resnet_centernet)
  train/        training loop, checkpoints, multi-GPU
  eval/         detection AP (evaluator) and tracking metrics (tracking)
  track/        annotate_doppler, mctrack_radar, frames (radar <-> world timing)
  util/         config loader, Doppler extraction, ego-Doppler removal,
                per-vehicle Doppler velocity
  viz/          overlays and videos
configs/        see above
tests/
third_party/
  RaFD/         RaFD reimplementation (arXiv:2509.16261) and its RADIATE configs
  SIRA/         SIRA reimplementation (arXiv:2411.02220); results in SIRA/RESULTS.md
  spinning-radar-doppler/   git submodule, the C++ reference that
                util/doppler_extract.py is a Python port of
```

`radar_det` imports RaFD and SIRA from `third_party/` directly, and SIRA imports
RaFD's data and evaluation code. Box geometry and the tracking metrics come from
`lidar_gt`.

---

## 4. Setup

- **Detection (steps 2 to 5 and the videos):** an environment with PyTorch 2;
  `third_party/RaFD/setup_env.sh` builds one. RaFD and SIRA do not run on PyTorch 1.
  `lidar_gt` and `pyboreas` must be importable:
  ```bash
  pip install -e RADAR_Detection --no-deps
  pip install -e LIDAR_Groundtruth/src --no-deps
  pip install -e LIDAR_Groundtruth/third_party/pyboreas
  ```
- **Tracking (steps 6 and 7):** the labelling pipeline's `ms3d` environment, which has
  ct_track and pyboreas. MCTrack itself runs in its own environment, given by
  `--mctrack-python`. See `LIDAR_Groundtruth/third_party/README.md`.
- **Submodule:** `git submodule update --init --recursive` fetches
  `spinning-radar-doppler`. It is a reference; nothing imports it.
- **Tests:** `python -m pytest RADAR_Detection/tests -q` in the PyTorch 2 environment.
  No GPU is needed, and seven tests are skipped where Boreas data is absent.
  `third_party/RaFD` and `third_party/SIRA` have their own `tests/`.
- **Machine-specific defaults:** `--data-root` and `--mctrack-python` of
  `mctrack_radar`, and `--spec` and `--data-root` of `tracking_video`, default to
  paths on the machine the experiments were run on. Pass them explicitly elsewhere.

---

## 5. RADIATE reproduction

Both detectors were first checked against their published RADIATE results, with four
input frames and three seeds per row. RADIATE defines no validation split, so each
run is reported at its best epoch on the test split.

| Row | Configs |
|---|---|
| RaFD, good weather | `third_party/RaFD/configs/rafd_paper_4f_temp.yaml` (seeds 0 and 1), `rafd_paper_4f_temp_s2_rerun.yaml` (seed 2) |
| RaFD, good + bad weather | `rafd_paper_4f_gb_temp.yaml` (seeds 0, 1, 2) |
| SIRA, good weather | `third_party/SIRA/configs/sira34_4f_good.yaml`, `_s1`, `_s2` |
| SIRA, good + bad weather | `sira34_4f_gb12_s0.yaml`, `_s1`, `_s2` |

RaFD seeds other than the one in the file are set on the command line:
`python train.py configs/rafd_paper_4f_temp.yaml --override seed=1 out_dir=<dir>`.
Per-seed SIRA numbers are in `third_party/SIRA/RESULTS.md`.

---

## 6. Trained models

The trained models are not hosted publicly. They are available on request: email the
author at ericx.xie@mail.utoronto.ca.

- **Radar detectors:** RaFD and SIRA trained on Boreas-RT, on raw radar images and on
  Doppler-undistorted images (ground-truth and radar-estimated ego velocity).
- **Lidar detectors:** the two fine-tuned PV-RCNN++ models of the labelling pipeline.
  These also need proof of Waymo Open Dataset registration; see
  `../LIDAR_Groundtruth/third_party/README.md`.

---

## 7. Conventions

- **BEV image.** Cartesian, ±75.2 m at 1024 × 1024 px (0.147 m per pixel), matching
  the lidar detector's range.
- **Frame rate.** The radar runs at 4 Hz. A scan takes about 250 ms, and each label
  is placed at the time its own azimuth was swept. `track/frames.py` uses the same
  timing when it moves boxes between the radar frame and the world.
- **Yaw.** Detection CSVs written by `eval --dump-csv` store the standard
  counter-clockwise heading. The label CSV and the tracker's output store the negated
  Boreas convention. `mctrack_radar --gt` selects the label convention when its input
  is a label CSV.
- **Velocity.** `vx, vy` are in the radar frame in every CSV. MCTrack works in the
  world frame; `mctrack_radar` rotates on the way in and out.
- **Labels are not human annotations.** They come from the lidar pipeline, so the
  detection and tracking numbers measure agreement with lidar-derived labels.
