# LIDAR_Groundtruth — FT MS3D Ensemble LiDAR labelling for Boreas

Generate **vehicle bounding-box ground truth** from Boreas RT LiDAR sequences, to
supervise a downstream radar-image detector. A LiDAR detector ensemble produces
tracked 3D boxes per frame; those boxes become the labels the radar model trains
against.

This branch (`main`) contains **only the production method** — *FT MS3D Ensemble* — as a
clean, reproducible pipeline. Every model variant we tried, the comparisons, and
the reproduction notes for them live on the `model_zoo` branch.

> **FT MS3D Ensemble** = 6 detector heads × {1,2,4} sweeps × {no-TTA, rwf_rwr} = **36
> detection views**, fused by MS3D Kernel-Based Fusion → SimpleTrack → temporal
> refinement into one `final_ps_dict.pkl` of tracked vehicle boxes. The 6 heads:
> 2× Waymo→Boreas fine-tuned PV-RCNN++ (anchor + center) + Lyft VoxelRCNN
> (anchor + center) + nuScenes VoxelRCNN (anchor + center).

---

## 1. Pipeline

```
 build            detect                 fuse                          render / evaluate
 ─────            ──────                 ────                          ─────────────────
 Boreas clip ──▶  36-view inference ──▶  KBF ▶ tracks ▶ temporal ──▶  final_ps_dict.pkl
 → MS3D dataset   (+ vehicle filter)     refinement                    → video / 3D-mAP+MOT
```

One YAML (`configs/ensemble_b.yaml`) is the single source of truth; the CLI builds
every stage from it. There are **no per-run scratch scripts** — `/raid` holds only
data, intermediate outputs, and videos.

| stage | command | what it does | code |
|-------|---------|--------------|------|
| 1 build  | `build`    | Boreas clip → MS3D `CustomDataset` (raw sweeps + poses) | `dataset.py` |
| 2 detect | `detect`   | 36 inference views, vehicle-filtered → `ensemble_detections.txt` | `detect.py` |
| 3 fuse   | `fuse`     | MS3D KBF → `generate_tracks` → `temporal_refinement` → `final_ps_dict.pkl` | `fusion.py` |
| 4 render | `render`   | camera + BEV video (yellow front face, score, track IDs) | `pipeline.py` + `video.py` |
| eval     | `evaluate` | 3D mAP + MOT metrics vs GT (labelled clip only) | `pipeline.py` + `eval.py` |

```bash
# full pipeline (run from the repo root, in the `ms3d` conda env)
python -m lidar_gt.cli run      --config LIDAR_Groundtruth/configs/ensemble_b.yaml
# or one stage at a time — e.g. re-tune fusion without re-running detection:
python -m lidar_gt.cli fuse     --config LIDAR_Groundtruth/configs/ensemble_b.yaml
python -m lidar_gt.cli render   --config LIDAR_Groundtruth/configs/ensemble_b.yaml
python -m lidar_gt.cli evaluate --config LIDAR_Groundtruth/configs/ensemble_b.yaml   # needs a labelled clip
```

## 2. Layout

```
LIDAR_Groundtruth/
├── README.md                     ← you are here
├── configs/
│   ├── ensemble_b.yaml           ← THE production config (single source of truth)
│   └── finetune/                 ← snapshotted fine-tune experiment configs
├── docs/finetuning.md            ← how to reproduce the 2 fine-tuned heads
├── src/
│   ├── pyproject.toml            ← `pip install -e` → console script `lidar-gt`
│   └── lidar_gt/
│       ├── boxes.py              ← Boxes: the common (N,7) box type — geometry,
│       │                            yaw convention, render, image projection
│       ├── data.py               ← BoreasData: pyboreas-backed per-frame accessors
│       ├── dataset.py            ← stage 1 — build the MS3D CustomDataset
│       ├── detect.py             ← stage 2 — 36-view inference + vehicle filter
│       ├── fusion.py             ← stage 3 — generate ps_config + run MS3D chain
│       ├── pipeline.py           ← orchestrator: run / stage_* / evaluate / load_labels
│       ├── detectors.py          ← load final_ps_dict / per-head result.pkl → Boxes
│       ├── tracks.py             ← per-track trajectories (velocity/filter SEAM)
│       ├── eval.py               ← Evaluator: 3D mAP (pyboreas) + MOT (py-motmetrics)
│       ├── video.py              ← VideoBuilder: camera + BEV panels
│       ├── finetune.py           ← reproduce the 2 fine-tuned heads
│       ├── cli.py                ← command-line entry
│       └── util/                 ← config schema, yaw/rotation transforms, BEV IoU
├── tests/test_core.py            ← geometry/eval/tracks/config unit + integration tests
├── third_party/                  ← MS3D + pyboreas (gitignored; see third_party/README.md)
└── weights/                      ← model weights (gitignored)
```
Repo-root `patches/ms3d.patch` is the only vendored-library edit (path fixes); see
`third_party/README.md`.

## 3. Setup

- **Env:** the `ms3d` conda env runs everything — it has `pyboreas`, MS3D's
  `pcdet`, the tracker, and (editable-installed) `lidar_gt`. Detection/fusion shell
  out to the same interpreter (`ms3d.python` in the config).
- **Vendored repos + weights + the `model_zoo`/`data` symlinks:** see
  `third_party/README.md`.
- **Install:** `pip install -e src` (into the `ms3d` env).
- **Test:** `python -m pytest tests/test_core.py -q` (geometry/eval tests need no GPU;
  the integration test runs if `boreas-objects-v1` is present).

## 4. Tuning

The whole tuning surface is in `configs/ensemble_b.yaml`:

- **`detect.heads / sweeps / tta`** — the ensemble composition (the locked set is 6
  heads × 3 sweeps × 2 TTA = 36 views). Head `name`s are unique so each view's
  outputs stay distinct.
- **`fusion.ENSEMBLE_KBF`** — `DISCARD` (votes needed to survive), `RADIUS`, `NMS`,
  per super-class `[Vehicle, Ped, Cyc]`.
- **`fusion.PS_SCORE_TH`** — positive/negative pseudo-label score thresholds.
- **`fusion.TRACKING`** — SimpleTrack birth/death/association for `VEH_ALL`,
  `VEH_STATIC`, `PEDESTRIAN`.
- **`fusion.TEMPORAL_REFINEMENT`** — track filtering, rolling-KBF, box propagation.
- **`render.*`** — fps, score threshold, panels, front-face colour, score text.

These map verbatim to MS3D's `ps_config` key names; `fuse` writes them into a
generated `runs/<name>/ps_config.yaml` (never patched into MS3D). Tune → `fuse` →
`evaluate` on the labelled `boreas-objects-v1` clip to get 3D mAP + IDF1/IDsw.

## 5. Extending (planned downstream features)

The fused labels carry track IDs, so `tracks.extract_tracks(labels)` gives
per-track trajectories — the substrate for the two planned features. Build them in
`tracks.py` so the labelling pipeline stays a clean producer of `final_ps_dict.pkl`:

- **Per-frame velocity** — finite-difference / smooth each track's world-frame
  centre (`Track.world_centers(poses)`; dt from `Track.timestamps`).
- **Track filtering** — select "good" tracks to train on (length, score stability,
  motion plausibility) via predicates over `Track`.

## 6. Reproducing the fine-tuned heads

The 2 Waymo→Boreas heads are a fixed input here; reproduce them once with
`lidar_gt.finetune` (build GT dataset → distributed train). Full recipe and the
locked hyperparameters: **`docs/finetuning.md`**.

## 7. Conventions

- **Yaw:** `Boxes[:, 6]` is the standard CCW heading (OpenPCDet/MS3D convention).
  pyboreas stores the opposite sign; conversion happens only at the pyboreas
  boundary (`Boxes.from_pyboreas`/`to_pyboreas`). See `boxes.py`.
- **`SHIFT_COOR = 2.05`** (lidar height) is applied/undone consistently; it must
  match between the fine-tune, the dataset config, and label loading.
- **`/raid`** is outputs/data/videos only — no functional code lives there.
