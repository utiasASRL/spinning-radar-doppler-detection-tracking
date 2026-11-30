# RaFD reproduction spec

Reconstructed from:
- RaFD paper: *Flow-Guided Radar Detection for Robust Autonomous Driving* (arXiv:2509.16261)
- SIRA paper: arXiv:2411.02220 (RaFD follows its benchmark convention)
- TempoRadar: CVPR 2022 (Li et al.) — original RADIATE detection benchmark
- RADIATE SDK: github.com/marcelsheeny/radiate_sdk (data loading + split convention)

RaFD's own code is NOT released. TempoRadar/SIRA code is NOT released. We reuse the
RADIATE SDK's split + box-parsing convention and reimplement the model + evaluator.

## Dataset (RADIATE) @ /raid/dli/radiate
- 61 scene folders, each with `meta.json` carrying `set` ∈
  {train_good_weather (31), train_good_and_bad_weather (12), test (17)}.
- Sensor used: `Navtech_Cartesian/*.png`, 1152×1152×3 uint8, 3 channels identical
  (grayscale). Radar power, values ~[0,164]. **Single-channel input.**
- Cartesian geometry: **0.173611 m/pixel**, radar at pixel center **(576, 576)**;
  full image spans ±100 m. (range_res=0.173611, range_cells=576.)
- Radar rate 4 Hz → consecutive frames **dt = 0.25 s**; frame gap τ = 1 frame.
- Annotations: `annotations/annotations.json`, list of tracks; each track has
  `class_name` and `bboxes[frame_idx]` = `{"position":[x,y,w,h], "rotation":deg}` or `[]`.
  `(x,y)` = top-left, `(w,h)` = size in pixels. Oriented-box center = (x+w/2, y+h/2).
  Rotation sign: gen_boundingbox uses `theta = deg2rad(-angle)` (SDK convention).

## Task definition (matches TempoRadar/SIRA/RaFD)
- **Single class "vehicle".** Exclude `pedestrian` and `group_of_pedestrians`.
  Everything else (car, van, truck, bus, motorbike, bicycle) → vehicle.
- **Center-crop 256×256 at native resolution** (pixels 448:704 in each axis); radar at
  crop center (128,128). Crop covers ±22.2 m. **Targets whose center is outside the crop
  are ignored** (train + eval). ~32% of all boxes fall inside.
- Splits (test set identical for both):
  - `good_weather`:        train = 31 good folders; test = 17 test folders.
  - `good_and_bad_weather`: train = 31 good + 12 bad folders; test = 17 test folders.
  - Reference frame counts: train_good 22383, +bad 9749, test 11305.

## Evaluation
- mAP@{0.3, 0.5, 0.7}, oriented (rotated) IoU, single class.
- VOC-style AP (all-point interpolation) — style not stated by papers; use all-point.
- Report mean ± std over multiple seeds/runs (paper reports ±std).
- Flow: End-Point Error (EPE) = mean L2 between predicted and GT flow vectors.

## Model (RaFD)
Base = CenterFormer with **ResNet-34** backbone/neck.
1. Backbone+neck → per-frame feature maps F_{t-τ}, F_t (size H_f×W_f, channels C_f).
2. **Feature enhancement**: Swin-style shifted-window attention, window H_f/2×W_f/2,
   single-head. Block: F̂ = T_w(F), F = T_sw(F̂).
3. **Flow branch**: encode via 2 weight-shared conv+BN → E∈R^{C_f/2×H×W}; align frames by
   ego-pose (bilinear warp); 2 global cross-attention blocks; 4D cost volume C∈R^{H×W×H×W}
   by feature similarity; flow V̂ = G − G·softmax(C) ∈ R^{2×H_f×W_f} (G = coord grid).
4. **Flow-guided propagation**: deformable attention with reference points shifted by flow
   r_{t-τ} = r_t − V̂; 2 blocks; propagate features t-τ→t (multi-frame: chain pairwise).
5. **Head** (DETR-style, center-based): conv head on propagated T̂_t → center heatmap;
   top-K peaks → queries → DETR decoder refines offset (ôx,ôy), size (ĥ,ŵ), orientation θ̂.

GT flow: for each object, render Gaussian region radius σ=max(f(hw), γ); flow at those
pixels = object displacement between frames (from box-center motion), background = 0.

## Training
- Adam, lr 2e-4, weight_decay 1e-2, **10 epochs**, batch **8** (paper: 8×RTX3090).
  Our HW: 4×V100-32GB → batch 2/GPU (or grad-accum to keep effective 8).
- Loss L = L_det + L_flow; L_flow = ||V̂ − V_gt||_1. Detection loss = CenterNet-style
  focal heatmap + L1 on offset/size + orientation loss (bin/L1).

## Target numbers to match (mAP@0.3 / 0.5 / 0.7)
| Method | frames | Good weather | Good+Bad weather | EPE |
|---|---|---|---|---|
| CenterPoint | 1 | 59.42 / 50.17 / 18.93 | 53.92 / 42.81 / 13.43 | — |
| CenterFormer | 1 | 61.79 / 52.57 / 19.24 | 57.13 / 44.80 / 14.55 | — |
| TempoRadar | 2 | 63.63 / 54.00 / 21.08 | 56.18 / 43.98 / 14.35 | — |
| **RaFD** | 2 | 65.89 / 55.13 / 22.75 | 61.95 / 50.23 / 17.58 | 0.1689 |
| SCTR | 4 | 68.06 / 57.03 / 22.62 | 66.01 / 52.55 / 19.18 | — |
| SIRA | 4 | 68.68 / 58.11 / 22.81 | 66.14 / 53.79 / 19.85 | — |
| **RaFD** | 4 | **69.36 / 59.47 / 23.92** | **68.83 / 54.20 / 18.84** | 0.1556 |

Ablation (4-frame, good weather):
Baseline 64.29/55.14/21.79 → +FeatEnh 66.92/56.80/22.41 → +Flow 67.76/57.78/22.69
→ +Flow-guided prop 69.36/59.47/23.92.

## Build plan (staged, each stage = a published target to verify against)
- **Stage A** — data pipeline + rotated-mAP eval + single-frame CenterPoint baseline
  (ResNet-34 + CenterNet heatmap head). Target: ~59/50/19 good weather.
- **Stage B** — CenterFormer transformer/DETR head. Target: ~62/53/19.
- **Stage C** — multi-frame + feature enhancement + flow branch + flow-guided propagation
  = full RaFD. Target: 69.36/59.47/23.92 (4-frame good weather) + EPE 0.156.

## Open assumptions to validate empirically
- Native-res 256 crop (no resize) — CONFIRMED from SIRA text.
- Whether train frames with zero in-crop GT are dropped (SDK drops empty frames). Assume
  drop-empty for train, keep-all for test until frame counts are reconciled.
- Feature-map stride (CenterFormer default 4 → H_f=W_f=64 for 256 input). Assume stride 4.
- AP interpolation style (VOC all-point). Rotation sign into eval matches SDK.
