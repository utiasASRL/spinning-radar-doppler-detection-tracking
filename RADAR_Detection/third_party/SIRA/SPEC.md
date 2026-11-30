# SIRA reproduction spec

Reconstructed from:
- SIRA paper: *SIRA: Scalable Inter-frame Relation and Association for Radar Perception*
  (arXiv:2411.02220, MERL). PDF at `_refs/sira_2411.02220.pdf`.
- TempoRadar paper: *Exploiting Temporal Relations on Radar Perception for Autonomous
  Driving* (arXiv:2204.01184, CVPR 2022) — SIRA's base detector. `_refs/temporadar_*.pdf`.
- RaFD reproduction (`../RaFD/`) — shared RADIATE loader, geometry, rotated-mAP evaluator.

Neither SIRA nor TempoRadar released code. We reuse the RaFD repro's data pipeline +
evaluator (cross-validated to ±0.3 mAP) and reimplement the model + tracker from the papers.

## Dataset (RADIATE) @ /raid/dli/radiate
Identical conventions to `../RaFD/SPEC.md` (single "vehicle" class, native-res 256×256
center crop at pixels 448:704, radar at (128,128), SDK rotation sign, splits
good=31 / good+bad=+12 / test=17 folders, 22383/9749/11305 ref frame counts).
Additions for SIRA:
- **Per-frame GT for all T frames** of a sample (detection loss is summed over frames).
- **Track IDs** (annotations.json track order = ID) for DEst supervision (needs object
  correspondence across frames) and MOT evaluation.
- **Frame gap τ**: TempoRadar sets the gap between successive frames to **3 for detection
  and 1 for tracking** (¶4.1). SIRA does not restate it. τ is a config param; we train
  both τ=3 and τ=1 variants for detection and use τ=1 for tracking.

## Model — SIRA-34 (T=4), hyperparameters from SIRA Table 5
| param | value |
|---|---|
| backbone | ResNet-34 (also -18), U-Net-style: 3 skip connections, output stride s=4 |
| feature map | Z_t ∈ R^{C×64×64} for 256 crop; **C not stated → assume 64** (tunable) |
| top-K features | K = 8 per frame |
| window size | U = 2 frames per temporal window |
| ETR stages | L = 1 |
| masked MCAs | H1 = 2 (TWA), H2 = 2 (TRWA) |
| patch merging | max |
| pos-enc dim | D_pos = 64, learnable linear map from normalized (x,y) ∈ [0,1]² |
| λ (assoc mix) | 0.5 (plateau λ∈[0.3,0.7]) |
| det score thr γ | 0.08 (tracker candidate gate) |
| birth thr β | 0.20 |

### Backbone input (Eq 5): cyclic channel-shifted stacks
Each window of U consecutive frames yields U feature maps from the SAME U raw frames,
channel-concatenated in cyclically shifted order (weights shared):
T=4, U=2 → windows {t,t-1}, {t-2,t-3}:
Z_t=F(I_t,I_{t-1}), Z_{t-1}=F(I_{t-1},I_t), Z_{t-2}=F(I_{t-2},I_{t-3}), Z_{t-3}=F(I_{t-3},I_{t-2}).
Backbone in_channels = U = 2. U=T=4 with M=K disables TRWA and reduces ETR to
TempoRadar-with-4-frames (= "TR-34 (4)" baseline rows).

### Top-K selector S_K (TempoRadar Eq 3 / SIRA Eq 18)
Pre-heatmap module G^pre-hm: conv → 1×64×64 map; P_t = coords of top-K values;
H_t = Z_t[P_t] ∈ R^{K×C}. G^pre-hm is trained with the SAME focal loss as the main
heatmap ("to rectify the feature selection").

### Masked MCA (Eq 4 + Eq 19)
X = [H ; P^enc] (keys/queries get pos enc, dim C+D_pos), V = H (values, no pos enc).
A(V,X) = softmax((M + q(X)k(X)^T)/√d) v(V). Additive mask M (Eq 19): allowed = self +
cross-frame (+1 bias), intra-frame off-diagonal = −1e10. After each MCA: FFN
(linear→linear) + LayerNorm + shortcut (TempoRadar ¶3.2). Multi-head; head count not
stated → assume 4 (tunable).

### TWA
Per window: concat U frames' top-K features → UK tokens; masked MCA × H1 (mask of dim
UK×UK). Output H^l for all T frames.

### TRWA
Partition each frame's K features (top-K rank order) into Ω patches of M features,
stride S. **M, S not in Table 5**; complexity note cites the special case U=2, M=K/2,
S=K/4 (50% overlap) → **assume M=4, S=2, Ω=3** for K=8. Regroup: new window (j,ω) for
j∈[0,U), ω∈[0,Ω) collects patch ω of frame j from EVERY original window (Eq 7) →
U·Ω=6 new windows × (T/U)·M = 8 tokens. Masked MCA × H2 (same intra-frame masking).
Reverse-regroup; overlapping positions merged with **max**.

### Stage & refill
(TWA→TRWA) = 1 stage, ×L=1. Enhanced features refilled into Z_t at their coordinates.

### Decoder heads (CenterPoint-style, on each refilled Z_t)
G^hm (1ch + sigmoid), G^b (w,l), G^r (sinθ,cosθ — single θ, NOT 2θ), G^o (2ch offset,
Eq 24 fractional part). GT heatmap: RBF kernel, σ ∝ box w,l (CenterNet gaussian_radius).
Decode: top-K=8 heatmap peaks (3×3 max-pool NMS) → per-peak w,l,θ,offset; rotated NMS
"to avoid excessive bounding boxes".

### DEst pseudo-direction head (SIRA Fig 4, Eq 10)
G^DEst(Z_t, Z_τ): concat (2C ch) → deformable conv → norm → conv → 2ch direction map;
sampled at position p (feature coords). Trained on ALL ordered pairs (t,τ), τ≠t,
sampled at GT centers p^gt_{t,k}: d^gt_{t|τ} = p^gt_{t,k} − p^gt_{τ,k} (needs track ids).
Inference: d̂_{T|T-τ} sampled at detection centers.

## Losses (Eq 14–17, 20–24)
L = Σ_{t=1..T} (L^BBox_t + L^DEst_t), every frame supervised with its own GT.
L^BBox_t = (1/N_gt)Σ_k(SL1 w,l + SL1 sin/cosθ + SL1 offset) + focal(main hm, α=2 β=4)
+ focal(pre-hm). L^DEst_t = (1/N_gt)Σ_k (1/(T-1)) Σ_{τ≠t} SL1(‖d̂−d^gt‖).
"Bidirectional backward-forward" = loss over all frames/pairs in one backward pass.
**SIRA vs ETR**: identical architecture; "ETR" rows are trained WITHOUT L^DEst.
Joint DEst training itself improves detection (Table 7: +2.3 mAP@0.5 full-size).

## Tracking — MCTrack (theirs; name-collides with our MCTrack ⇒ code name `sira_track`)
Base: OC-SORT-style KF tracker (also CenterTrack variant reported). Per frame:
1. Detections with score > γ=0.08 are association candidates.
2. Pseudo-tracklet per detection: ẑ_{T-τ} = z_T − d̂_{T|T-τ} (τ=1..T-1);
   v̂_t = forward directions between consecutive ẑ.
3. Similarity C^MCTrack = λ·C^angle + (1−λ)·C^tracklet, λ=0.5:
   - C^tracklet = (1/(T-1)) Σ_τ GIoU(B_{z_{T-τ}}, B_{ẑ_{T-τ}}) — track's stored last
     T−1 observations vs detection's pseudo-tracklet (SORT-based trackers only).
   - C^angle = GIoU(B_{z_T}, B_{x̂^R_{T|T-1}}) — detection vs KF prediction rotated by
     φ_ave about the last updated position; φ_ave = mean angle between consecutive v̂.
   - GIoU on axis-aligned boxes (assumption; OC-SORT/GIoU convention).
4. Hungarian assignment on similarity; unmatched detections with score > β=0.20 birth
   new tracks; deletion per OC-SORT max_age (not stated → tunable, default 3 @ 4 Hz).

## Training (SIRA Table 5)
Adam, lr 5e-4, batch 16, 10 epochs, step ×0.1 @ epoch 5 (good) / epoch 2 (good+bad).
Weight decay 1e-2 (detection params) / 1e-5 (DEst params). 1 GPU. No augmentation
mentioned → none. Paper reports mean ± std over **10 seeds** (we run 2–3).

## Evaluation
- Detection: rotated-IoU mAP@{0.3,0.5,0.7}, VOC all-point (RaFD evaluator, shapely;
  paper used DOTA toolkit — cross-validated ±0.3 mAP). Same protocol caveat as RaFD:
  the paper's evaluator is unreleased; match = within a few mAP absolute AND
  reproducing the SIRA − TempoRadar delta.
- MOT: py-motmetrics, CLEAR + IDF1; match distance 1 − IoU(rotated), threshold 0.5
  (assumption; paper cites MOT16, MOTP = "average IoU" ≈ 0.70 → IoU matching).
  Metrics: MOTA, MOTP, IDF1, IDs, FP, FN, Frag, MT, ML, PT over the test split.

## Target numbers
### Detection, mAP@0.3 / 0.5 / 0.7 (Tables 1 & 6; mean over 10 seeds)
| Model (frames) | Good weather | Good+bad |
|---|---|---|
| TR-18 (2) | 62.79 / 53.11 / 20.57 | 58.87 / 46.42 / 15.59 |
| TR-34 (2) | 63.63 / 54.00 / 21.08 | 56.18 / 43.98 / 14.35 |
| TR-34 (4) | 67.48 / 57.01 / 22.46 | 64.60 / 51.99 / 19.03 |
| SIRA-18 (4) | 67.28 / 56.98 / 21.95 | 65.37 / 52.88 / 19.66 |
| **SIRA-34 (4)** | **68.68 / 58.11 / 22.81** | **66.14 / 53.79 / 19.85** |

(std ~±1–2 mAP; single-frame baselines: CenterPoint-34 59.42/50.17/18.93.)

### MOT, good-weather split (Tables 2 & 8)
| Model | MOTA | MOTP | IDF1 | IDs | FP | FN | Frag | MT | ML | PT |
|---|---|---|---|---|---|---|---|---|---|---|
| TR-34 (2) OC-SORT | 40.74 | — | 45.01 | 151 | — | — | 291 | 124 | — | 172 |
| TR-34 (4) OC-SORT | 44.01 | — | 44.27 | 354 | — | — | 497 | 194 | — | 333 |
| ETR-34 (4) OC-SORT | 47.11 | 70.08 | 50.04 | 540 | 1411 | 4523 | 481 | 343 | 120 | 313 |
| **SIRA-34 (4) OC-SORT** | **47.79** | 70.09 | **51.13** | 523 | 1408 | 4513 | 488 | 342 | 120 | 314 |

## Build plan (staged; each stage validates against published numbers)
- **Stage A — TempoRadar-34 (2f)**: backbone + top-K + TRL (masked MCA ×2) + heads.
  Target 63.63/54.00/21.08 good weather (τ per gap experiment).
- **Stage B — ETR**: generalize to T=4: (B1) U=4,M=K ⇒ TR-34(4) target 67.48/57.01;
  (B2) U=2 + TRWA ⇒ ETR-34(4) (no published det-only number; Table 3b row (2,2) =
  SIRA config).
- **Stage C — +DEst joint training ⇒ SIRA-34(4)**: target 68.68/58.11/22.81.
- **Stage D — tracker + MOT eval**: OC-SORT baseline on TR/ETR dets, then MCTrack
  association. Targets: ETR 47.11/50.04 → SIRA 47.79/51.13 MOTA/IDF1.
- **Stage E — good+bad split + 2–3 seeds**; then port to radar_det for Boreas RT
  (mirror `rafd_det.py`).

## Open assumptions to validate empirically
- C (feature channels) = 64; MCA heads = 4.
- TRWA patch M=4, S=2 (50% overlap) for K=8.
- Detection frame gap τ: 3 (TempoRadar convention) vs 1 — train both, pick matcher.
- GIoU in association is axis-aligned; MOT match threshold IoU 0.5 rotated.
- OC-SORT extras (ORU/OCM) unstated in SIRA — start plain SORT-KF + Eq 11, add if short.
- Pre-hm and main hm are separate heads (both focal-supervised).
