# LIDAR_Groundtruth — LiDAR-to-radar vehicle labelling for Boreas-RT

Generate **tracked vehicle bounding boxes** from Boreas-RT LiDAR sequences and
transfer them into each radar frame, to supervise a radar detector. No radar
ground truth exists for Boreas-RT; these labels are the supervision.

Two Waymo→Boreas fine-tuned PV-RCNN++ heads (anchor + center) are run as
2 heads × {1,2,4} sweeps × {no-TTA, `rwf_rwr` TTA} = **12 detection views**,
fused by MS3D Kernel-Based Fusion, tracked offline by MCTrack, refined by a
continuous-time trajectory fit (ct_track), and re-timed per radar azimuth.

---

## 1. Pipeline

```
 build ─▶ detect ─▶ fuse ─▶ mctrack ─▶ ct_track ─▶ transfer
 Boreas    12-view   KBF +    track ids   trajectory   radar-frame
 sweeps    sweep     refine   + velocity  fit          labels
```

One YAML is the experiment; the CLI builds every stage from it. There are no
per-run scratch scripts.

| # | command | what it does | output | code |
|---|---------|--------------|--------|------|
| 1 | `build`    | Boreas sweeps → MS3D `CustomDataset` (deskewed, vehicle-aligned) | `outputs/ms3d/` | `dataset.py` |
| 2 | `detect`   | 12 inference views, vehicle-filtered | `runs/<name>/ensemble_detections.txt` | `detect.py` |
| 3 | `fuse`     | MS3D KBF → SimpleTrack → temporal refinement | `ps/final_ps_dict.pkl` | `fusion.py` |
| 4 | `mctrack`  | offline MCTrack: persistent track ids, gap interpolation, track-level score, world velocity | `ps/final_ps_dict_mctrack.pkl`, `tracks/*_mctrack{,_lidarframe}.csv` | `mctrack.py`, `mctrack_runner.py` |
| 5 | `ct_track` | continuous-time trajectory fit, score refinement, fragment merging | `tracks/ct_track/**/CT_TRACK_*.csv`, `tracks/labels_lidar/`, `<seq>_lidarframe.mp4` | `util/export.py` |
| 6 | `transfer` | sample each trajectory at the time the radar beam swept it | `transfer/<seq>_radar.csv`, `transfer/labels_radar/`, `<seq>_radarframe.mp4` | `transfer.py` |

`ms3d` runs stages 1–3 in one command. Further subcommands: `csv` (re-dump the
CSVs from an existing MCTrack pkl), `ct_video` (full-route video from an existing
CT_TRACK csv), `render` / `render_mctrack` (rotated-frame debug video of the
stage 3 / stage 4 labels), `evaluate` (3D mAP + MOT of the fused labels against
ground truth, labelled clips only).

```bash
# from the repo root, in the `ms3d` conda env
CFG=LIDAR_Groundtruth/configs/zfull/zfull_ms3d.yaml
python -m lidar_gt.cli ms3d     --config $CFG     # build + detect + fuse
python -m lidar_gt.cli mctrack  --config $CFG
python -m lidar_gt.cli ct_track --config $CFG
python -m lidar_gt.cli transfer --config $CFG
```

A config with a `sequences:` list runs every sequence in turn; `--sequence <name>`
restricts it to one. Sequences are independent: one failing does not stop the
rest, and failures are listed at the end. Every stage skips work whose output
already exists (per detection view, so an interrupted sweep resumes); `--force`
redoes it.

## 2. Configs

```
configs/
├── zfull/
│   ├── zfull_ms3d.yaml       ← the pipeline config, 28 routes (regional / skyway / suburbs / urban)
│   ├── zfull_mctrack.yaml    ← MCTrack tracker settings (also the code default)
│   └── run_lanes.sh          ← overlaps stages across routes (build / detect / fuse / mctrack lanes)
├── zother/
│   ├── zother_ms3d.yaml      ← same pipeline, 31 more routes (industrial / forest / farm / freeway / tunnel)
│   ├── zfreeway3_ms3d.yaml   ← one further freeway route
│   ├── zother_mctrack.yaml
│   └── run_lanes.sh
├── objects_v1_final_nodeskew/   ← label-quality evaluation on annotated clips (section 7)
├── finetune/                    ← configs that produced the two detector heads (section 6)
└── render_full_videos.sh        ← full-route lidar + radar videos for every labelled route
```

The three `*_ms3d.yaml` files differ only in their sequence list, paths, GPU list
and `mctrack.conf_th` (0.7 in zfull, 0.8 in zother). Per-sequence paths come from
the `{region}` / `{sequence}` tokens.

Each sequence writes to its own `outputs/` folder:

```
outputs/
├── ms3d/                MS3D dataset (sequences/, ImageSets/) + ps/ (stages 1–4)
├── tracks/              MCTrack CSVs, ct_track/, labels_lidar/     (stages 4–5)
├── transfer/            <seq>_radar.csv, labels_radar/             (stage 6)
└── <seq>_{lidarframe,radarframe}.mp4
```

## 3. Layout

```
LIDAR_Groundtruth/
├── configs/                      ← section 2
├── src/
│   ├── pyproject.toml            ← `pip install -e` → console script `lidar-gt`
│   └── lidar_gt/
│       ├── cli.py                ← command-line entry
│       ├── pipeline.py           ← orchestrator: one function per stage
│       ├── data.py               ← BoreasData: pyboreas-backed per-frame accessors
│       ├── boxes.py              ← Boxes: the common (N,7) box type, yaw convention, projection
│       ├── dataset.py            ← stage 1
│       ├── detect.py             ← stage 2
│       ├── fusion.py             ← stage 3
│       ├── mctrack.py            ← stage 4 (calls mctrack_runner.py in the `mctrack` env)
│       ├── transfer.py           ← stage 6
│       ├── detectors.py          ← load final_ps_dict / per-head result.pkl → Boxes
│       ├── tracks.py             ← per-track trajectory view of the labels
│       ├── eval.py               ← 3D mAP (pyboreas) + MOT (py-motmetrics)
│       ├── video.py              ← camera + BEV video
│       ├── viz_stages.py         ← side-by-side BEV of one frame at each fusion stage
│       ├── finetune.py           ← reproduce the two fine-tuned heads
│       └── util/                 ← config schema, export (stage 5), CSV conversion, transforms
├── tests/                        ← test_core.py, test_transfer.py
├── third_party/                  ← MS3D, pyboreas, MCTrack, ct_track (gitignored; see third_party/README.md)
└── weights/                      ← pretrained weights (gitignored)
```

## 4. Setup

- **Environments:** `ms3d` runs the pipeline (pyboreas, MS3D's `pcdet`, ct_track,
  and editable-installed `lidar_gt`). MCTrack runs in its own `mctrack` env, and
  the stage 6 check video uses the `radar` env (it calls `radar_det`). The
  interpreter for each is set in the config (`ms3d.python`, `mctrack.python`,
  `export.python`, `transfer.video_python`).
- **Vendored repos and model files:** the four repos under `third_party/` are git
  submodules (`git submodule update --init --recursive`). The Waymo models and our
  fine-tuned checkpoints are not public; how to request and install them is in
  `third_party/README.md`.
- **Install:** `pip install -e LIDAR_Groundtruth/src` (into the `ms3d` env).
- **Test:** `python -m pytest LIDAR_Groundtruth/tests -q`. No GPU needed; the
  integration test runs only if `boreas-objects-v1` is present, and
  `test_transfer.py` is skipped where ct_track is not installed.
- **Paths:** the configs and launch scripts hold absolute paths for the machine
  they were run on (data root, conda interpreters, repo root). Edit them for
  another machine.

## 5. Tuning

Everything tunable is in the `*_ms3d.yaml` config:

- **`data`** — `rotate_deg` (vehicle-align rotation applied before detection),
  `deskew` (remove ego motion from each sweep), `ego_rect` (ego footprint to strip).
- **`detect.heads / sweeps / tta`** — the ensemble composition. Head `name`s must
  be unique; they namespace each view's outputs.
- **`fusion.ENSEMBLE_KBF`** — `DISCARD` (votes needed to survive), `RADIUS`, `NMS`,
  per super-class `[Vehicle, Ped, Cyc]`.
- **`fusion.PS_SCORE_TH`**, **`fusion.TRACKING`**, **`fusion.TEMPORAL_REFINEMENT`** —
  MS3D's own keys, written verbatim into a generated `runs/<name>/ps_config.yaml`
  (never patched into MS3D).
- **`mctrack.conf_th`** — track score at which a box is written back as confident.
- **`export`** — ct_track options, `crop_range_m` (drop boxes outside the detector
  range), video sampling.
- **`transfer`** — radar BEV range, samples per scan window, check-video windows.

ct_track applies two score cutoffs from its own config: `min_load_score` (0.5,
which boxes enter the fit) and `min_refined_score` (0.8, tracks kept after the
fit). The second is the final label threshold.

## 6. Fine-tuned heads

The two detectors are PV-RCNN++ models fine-tuned from Waymo onto Boreas, an
**anchor** head and a **center** head, both at **epoch 10**. They are a fixed
input to the pipeline; reproduce them once with the steps below.

**Inputs**
- **Init:** Waymo-pretrained PV-RCNN++ all-class checkpoints, loaded in full (no
  head surgery):
  `MS3D/model_zoo/waymo_pretrained/waymo_pv_rcnn_plusplus_resnet_{anchorhead,centerhead}_4f_xyzt_allcls.pth`.
- **Labels:** `boreas-objects-v1/labels_detection` (KITTI-style `.txt` per frame),
  38 clips split 27 train / 6 val / 5 test.
- **Configs:** `configs/finetune/`
  - `boreas_gtft_v3_rot45_pv_rcnn_plusplus_{anchorhead,centerhead}_4f.yaml` — model
    and training settings, one per head. Place under `MS3D/tools/cfgs/target_custom/`.
  - `boreas_objects_finetune_v3_rot45_dataset.yaml` — the dataset both heads
    include through `_BASE_CONFIG_` (absolute `DATA_PATH`, `SHIFT_COOR [0,0,2.05]`).
    Place under `MS3D/tools/cfgs/dataset_configs/`.

**Recipe**
- Vehicle = Car ∪ Misc (merged, Waymo-style); 3-class `[Vehicle, Pedestrian,
  Cyclist]`, trained on Vehicle. Boxes with zero points are dropped.
- Standard CCW heading (= −stored phi). No `gt_sampling`. `SHIFT_COOR 2.05`.
- Sweeps, poses and boxes are rotated +45° so the model trains in the
  vehicle-aligned frame the pipeline detects in.
- World augmentation: flip x/y, rotation ±0.785 rad, scale 0.95–1.05.
- Optimizer `adam_onecycle`, 10 epochs, batch 2 × 3 GPUs (effective 6), LR 2e-4,
  weight decay 1e-3, momentum 0.9, moms [0.95, 0.85], pct_start 0.1, div 10,
  decay [7, 9] × 0.1, grad-clip 10.
- Trained on the raw (non-deskewed) sweeps, because the annotations were drawn on
  them. A re-fine-tune on deskewed sweeps was rejected: the points moved but the
  boxes did not, which baked in a ~0.3 m offset (mAP@0.7 38 against 80).

**Run**
```bash
# 1. Build the annotated dataset from an unlabelled MS3D build of the same clips
python -m lidar_gt.finetune build \
  --base   /raid/exi/ms3d_workdir/boreas_objects_finetune \
  --labels /raid/exi/boreas-objects-v1/labels_detection \
  --out    /raid/exi/ms3d_workdir/boreas_objects_finetune_v3_rot45 \
  --rotate-deg 45

# 2. Fine-tune each head (distributed, 3 GPUs)
for HEAD in anchorhead centerhead; do
  python -m lidar_gt.finetune train --head $HEAD \
    --cfg cfgs/target_custom/boreas_gtft_v3_rot45_pv_rcnn_plusplus_${HEAD}_4f.yaml \
    --extra-tag gtft_v3_rot45 \
    --ms3d-root LIDAR_Groundtruth/third_party/MS3D --python $(which python)
done
```
Checkpoints land at
`MS3D/output/target_custom/boreas_gtft_v3_rot45_pv_rcnn_plusplus_{anchorhead,centerhead}_4f/gtft_v3_rot45/ckpt/checkpoint_epoch_10.pth`,
the `ckpt:` paths of the two heads in every `*_ms3d.yaml`.

## 7. Label-quality evaluation

`configs/objects_v1_final_nodeskew/` runs the same pipeline on the five
`boreas-objects-v1` test clips (749 human-labelled frames, never seen in
fine-tuning), one config per clip:

```bash
bash LIDAR_Groundtruth/configs/objects_v1_final_nodeskew/run.sh   # build → ct_track, 2 lanes
```

These configs set `data.deskew: false`. The annotations were drawn on raw sweeps,
so scoring deskewed output against them measures the frame offset (roughly ego
speed × 0.05 s) and not label quality. This run therefore measures the pipeline in
the annotators' frame; the production runs keep `deskew: true`.

## 8. Conventions

- **Yaw:** `Boxes[:, 6]` is the standard CCW heading (OpenPCDet/MS3D convention).
  pyboreas stores the opposite sign; conversion happens only at the pyboreas
  boundary (`Boxes.from_pyboreas` / `to_pyboreas`) and in the stage 5 export.
- **Frames:** stages 1–4 work in the vehicle-aligned frame (the lidar frame
  rotated by `data.rotate_deg`). Stage 5 undoes the rotation, so everything from
  `*_mctrack_lidarframe.csv` onward is in the true lidar frame; stage 6 output is
  in the radar frame.
- **`SHIFT_COOR = 2.05`** (lidar height) is added by MS3D and stripped in the
  stage 5 export. It must match between the fine-tune, the dataset config and
  label loading.
- **Velocity:** `vx, vy` are ground-referenced (a parked car reads ~0). They are
  in the world frame in `*_mctrack.csv`, rotated into the lidar frame from
  `*_mctrack_lidarframe.csv` onward, and in the radar frame in `<seq>_radar.csv`.
- **Outputs** (datasets, labels, videos) live under the data root; no code lives
  there.
