# SIRA reproduction — architecture & code decisions

Sibling of `../RaFD`, same conda env (`rafd`, torch 2.4.1 cu121) + `pip install motmetrics`.
`sira/__init__.py` puts `../RaFD` on sys.path; we IMPORT (never copy) from `rafd`:
`rafd.data.geometry` (box conventions), `rafd.data.split`, `rafd.eval.rotated_map`
(the cross-validated detection evaluator — identical protocol keeps SIRA/RaFD numbers
comparable), `rafd.models.gaussian`, `rafd.models.centernet.focal_loss/_nms`.
Runs → `/raid/exi/sira/runs/<name>` (outputs only, per repo policy); nohup logs → `logs/`.

## Data — `sira/data.py: RadiateSeq`
Like `rafd.data.radiate.RadiateDetection` but returns, per sample:
- `imgs [T,1,256,256]` raw frames t-(T-1)τ … t (clamped at sequence start),
- `boxes_t` list(T) of (N_t,5) — every frame supervised (SIRA Eq 14),
- `ids_t` list(T) of (N_t,) int track ids (annotations.json track index) for DEst GT
  and MOT eval. Same crop/class/drop-empty conventions as RaFD (drop-empty keys on the
  CURRENT frame). Frame gap `tau` config (det: 3 vs 1 experiment; tracking: 1).

## Model — `sira/models/`
- `backbone.py: SkipResNet` — TempoRadar Fig 5 U-Net: torchvision resnet18/34 encoder
  (in_channels=U), decoder upsamples 32→16→8→4 with 3 skip concats (layer3,2,1) +
  conv-BN-ReLU per level → `[B, C=64, 64, 64]`. (RaFD's DeconvNeck has no skips ⇒ new.)
- `etr.py`:
  - `cyclic_stacks(imgs, T, U)` → T stacked inputs; window w covers frames
    {t-wU … t-wU-U+1}, member j is that window's frames rolled by j (Eq 5). Backbone
    runs once on `[B*T, U, 256, 256]`.
  - `TopK`: 3×3-conv pre-heatmap → per-frame top-K coords + gathered features.
  - `MaskedMCA`: nn.MultiheadAttention-free manual impl (needs additive mask + separate
    K/Q dim C+D_pos vs V dim C): q,k over `[H;posenc]`, v over `H`, additive mask M per
    Eq 19 (+1 allowed, −1e10 intra-frame off-diag), n_heads=4, then FFN+LN+residual.
  - `TWA`: reshape to per-window token groups, MaskedMCA ×H1.
  - `TRWA`: patch view (K=8 → M=4, S=2, Ω=3 patches with overlap), regroup to U·Ω
    windows of (T/U)·M tokens, MaskedMCA ×H2, reverse-regroup, overlap-merge max.
    Skipped entirely when U==T (ETR ⇒ TempoRadar reduction).
  - `refill`: scatter enhanced K features back into Z_t at their coords.
- `heads.py`: `CenterHead` clone with single-θ ori target `(sin θ, cos θ)` (paper order,
  Eq 22) + smooth-L1 at GT centers (Eq 21–24: offset = frac(center/s)); focal on main
  hm AND pre-hm (both α=2 β=4); decode = top-K=8 peaks after 3×3 maxpool NMS + optional
  rotated NMS. Note vs RaFD: no 2θ (faithful), smooth-L1 not L1, per-GT-center sampling
  not dense-masked (equivalent given mask, we keep the dense-mask impl with SL1).
- `dest.py: DEst` — input concat(Z_t, Z_τ) [2C]; offset conv → torchvision
  DeformConv2d(2C→C) → GroupNorm → ReLU → 1×1 conv → 2ch map; bilinear-sampled at
  query points. Training: all T(T-1) ordered pairs at GT centers of frame t,
  d_gt = p_t − p_τ in feature coords, matched by track id; smooth-L1 (Eq 17).
- `sira.py: SIRA(nn.Module)` — variants by config: `use_trwa` (U<T), `use_dest`.
  `variant: tr2 | tr4 | etr | sira` map to (T,U,use_dest) =
  (2,2,F), (4,4,F), (4,2,F), (4,2,T). loss() sums L^BBox over T frames (+L^DEst);
  detect() decodes current frame; dest_at() returns d̂_{T|T-τ} at given points.

## Training — `sira/engine/trainer.py`
Adapted from rafd trainer: Adam lr 5e-4, batch 16, 10 epochs, MultiStepLR ×0.1 @[5]
(good) / @[2] (g+b); two param groups: wd 1e-2 (all) / 1e-5 (DEst); AMP; per-epoch
rotated-mAP eval on test via `rafd.eval.rotated_map`; log.jsonl same schema.
No augmentation (paper-silent). ~22k samples/epoch, model ~21M params → V100 ok.

## Tracking — `sira/track/` (code name sira_track; NOT our lidar MCTrack)
- `kf.py`: SORT constant-velocity KF, state [x,y,s,r,ẋ,ẏ,ṡ] (OC-SORT's).
- `assoc.py`: GIoU (axis-aligned) on (cx,cy,w,h); pseudo-tracklet from DEst
  (ẑ_{T-τ} = z_T − s·d̂_{T|T-τ} in crop px, box size carried); C^tracklet vs track's
  stored per-frame observations (absolute frame index; missing τ skipped+renormalized);
  C^angle rotates KF prediction displacement by detection's φ_ave (signed angles via
  atan2(cross,dot); undefined v̂ pairs skipped, φ_ave=0 if none).
- `tracker.py`: per-frame steps predict→associate(Hungarian on similarity, gate
  sim>min_sim)→update→delete(max_age)→init(score>β). similarity: `iou` (OC-SORT
  baseline) | `mctrack` (λ·C^angle+(1−λ)·C^tracklet). γ=0.08 candidate gate, β=0.20
  birth, λ=0.5. Tunables (paper-silent): max_age=4, min_hits=1, min_sim.
- `engine/mot.py`: run per test folder (τ=1 sliding T-window), accumulate
  py-motmetrics (dist = 1 − rotated IoU, thr 0.5), report MOTA/MOTP/IDF1/IDs/FP/FN/
  Frag/MT/ML/PT summed/computed over all sequences.

## Verification
- `tests/test_sira.py` (pytest): mask matrix exact vs Eq 19; cyclic stack order;
  TRWA regroup/reverse round-trip identity (merge=max over overlaps); refill scatter;
  decode↔encode round-trip on synthetic boxes; DEst GT pairing by track id;
  GIoU known values; pseudo-tracklet arithmetic; KF sanity; motmetrics on toy seq.
- Stage gates (SPEC targets): A TR-34(2) ≈63.6/54.0 → B1 TR-34(4) ≈67.5/57.0 →
  B2 ETR-34(4) → C SIRA-34(4) ≈68.7/58.1 → D MOT ≈47.8/51.1.
- One run per GPU (4×V100), detached setsid+nohup, per-epoch test mAP in log.jsonl.

## Known tunables for the recursive-match loop
C (64→128), MCA heads, TRWA (M,S), τ (1 vs 3), lr/batch (paper batch 16 on 1 GPU),
pretrained backbone on/off, eval score_thr, rotated-NMS, heatmap min_overlap radius,
tracker max_age/min_hits/min_sim, GIoU rotated vs axis-aligned, MOT match threshold.
