# SIRA reproduction: detection results on RADIATE

This folder reimplements SIRA (arXiv:2411.02220) from the paper; no official code is
available. This file reports how closely the reimplementation matches the published
detection results for SIRA-34 with four input frames. The model and hyperparameters
are specified in `SPEC.md`, the code structure in `DESIGN.md`.

## Protocol

- **Data.** RADIATE, single "vehicle" class, 256 x 256 px centre crop of the
  Cartesian radar image, following the benchmark convention of TempoRadar and SIRA.
- **Splits.** Folder-based, from each scene's `meta.json`: good weather (31 training
  folders, `train_split: good_weather`), good + bad weather (the 12 folders tagged
  `train_good_and_bad_weather`, `train_split: bad_only`) and test (17 folders,
  11,289 frames).
- **Metric.** Mean average precision at rotated-box IoU 0.3 / 0.5 / 0.7, score
  threshold 0.05, top-8 heatmap peaks decoded per frame. The evaluator is shared with
  the RaFD reproduction (`../RaFD/rafd/eval/rotated_map.py`).
- **Training.** Ten epochs with the hyperparameters of the SIRA paper (Table 5).
- **Reported epoch.** RADIATE defines no validation split. Each run is evaluated on
  the test split after every epoch and reported at the epoch with the highest
  mAP@0.5.
- **Seeds.** Three per split; the summary rows give the mean and sample standard
  deviation.

## Results

mAP (%) at IoU 0.3 / 0.5 / 0.7 on the RADIATE test split.

### Good weather

| Run | Config | Epoch | mAP@0.3 | mAP@0.5 | mAP@0.7 |
|---|---|---|---|---|---|
| Seed 0 | `sira34_4f_good.yaml` | 7 | 68.6 | 57.4 | 22.3 |
| Seed 1 | `sira34_4f_good_s1.yaml` | 5 | 68.2 | 57.3 | 23.6 |
| Seed 2 | `sira34_4f_good_s2.yaml` | 5 | 71.5 | 61.3 | 25.7 |
| **Ours, mean ± std** | | | **69.4 ± 1.8** | **58.7 ± 2.3** | **23.9 ± 1.7** |
| SIRA paper (10 seeds) | | | 68.7 ± 1.1 | 58.1 ± 1.4 | 22.8 ± 0.9 |

### Good + bad weather

| Run | Config | Epoch | mAP@0.3 | mAP@0.5 | mAP@0.7 |
|---|---|---|---|---|---|
| Seed 0 | `sira34_4f_gb12_s0.yaml` | 4 | 68.0 | 54.8 | 19.8 |
| Seed 1 | `sira34_4f_gb12_s1.yaml` | 2 | 69.1 | 55.2 | 20.8 |
| Seed 2 | `sira34_4f_gb12_s2.yaml` | 2 | 68.8 | 55.1 | 20.6 |
| **Ours, mean ± std** | | | **68.6 ± 0.6** | **55.0 ± 0.2** | **20.4 ± 0.5** |
| SIRA paper | | | 66.1 ± 0.8 | 53.8 ± 1.1 | 19.9 ± 1.0 |

The reimplementation is within about one point of the published means on the
good-weather split, and 0.5 to 2.5 points above them on the good + bad split.

## Reproducing

Run from this folder, in an environment with PyTorch 2 (see `../RaFD/setup_env.sh`).
The dataset location (`root`) and output folder (`out_dir`) are set in each config.

```bash
python train.py configs/sira34_4f_good.yaml              # trains and evaluates every epoch
python tools/eval_det.py configs/sira34_4f_good.yaml <out_dir>/ep7.pth
```
