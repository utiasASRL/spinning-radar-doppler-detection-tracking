# SIRA reproduction — results (2026-08-20)

**Official SIRA checkpoint of this reproduction:**
`/raid/exi/sira/runs/sira34_4f_good/ep7.pth`
(SIRA-34, 4 frames, good-weather split, epoch 7 of 10; user-selected 2026-08-20).
Detection 68.6/57.4/22.3 vs paper 68.68/58.11/22.81; also the best tracking checkpoint
(every other epoch ep2–ep9 scored worse at the calibrated operating point). All Boreas
transfer/comparison work builds from this checkpoint's training recipe.

Reproduction of SIRA (arXiv:2411.02220) + its base TempoRadar on RADIATE, from the
papers (no released code). Protocol: RaFD-repro data conventions + rotated-IoU VOC
evaluator (cross-validated ±0.3 mAP); MOT via py-motmetrics, 1−rotated-IoU dist @0.5.
Reproduction philosophy: paper-explicit values verbatim; paper-silent knobs chosen to
minimize distance to the paper's full metric row (match, don't exceed).

## Detection, RADIATE test (mAP@0.3 / 0.5 / 0.7, score_thr 0.05, decode top-8)

| Model (frames), split | Ours | Paper | note |
|---|---|---|---|
| TR-34 (2f) good | 67.2 / 57.0 / 23.5 | 63.63 / 54.00 / 21.08 | val-loss ep7; best-ep 69.4/60.0/24.5 |
| TR-34 (4f) good | 64.7 / 53.6 / 21.6 | 67.48 / 57.01 / 22.46 | val-loss ep7; best-ep 67.4/56.0/23.5 |
| ETR-34 (4f) good | 67.1 / 56.5 / 22.8 | — (no det-only row) | ep6 (val-loss curve noisy: ep1 argmin 4.30 vs ep6 4.38) |
| **SIRA-34 (4f) good** | **68.6 / 57.4 / 22.3** | **68.68 / 58.11 / 22.81** | **ep7 (user-selected; near-exact match)** |
| TR-34 (4f) good+bad | 70.5 / 59.0 / 21.9 | 64.60 / 51.99 / 19.03 | val-loss ep6; above paper |
| SIRA-34 (4f) good+bad | 75.3 / 63.2 / 26.2 | 66.14 / 53.79 / 19.85 | val-loss ep4; above paper |

- τ probe: TR-2f τ=3 (TempoRadar's stated det gap) ≤ τ=1 → τ=1 everywhere.
- Decode top-8 → top-32 lifts SIRA good to 70.2/58.6/22.5 (recall cap); top-8 kept as
  the closer match to the paper.
- good+bad ABOVE paper on both stacks = same anomaly the RaFD repro documented
  (opposite trend vs papers); systematic, protocol-level, not a bug in either repro.
- Orderings all reproduce: SIRA > ETR > TR-4f > TR-2f (good); SIRA > TR (g+b).

## Tracking (MOT), RADIATE test, good-weather models

Tracker = classical KF (SORT/OC-SORT style) + Hungarian on the paper's similarity
C = λ·C^angle + (1−λ)·C^tracklet from DEst pseudo-tracklets. λ=0.5 (paper).

| Row | MOTA | MOTP(IoU) | IDF1 | IDs | FP | FN | Frag |
|---|---|---|---|---|---|---|---|
| Paper SIRA-34(4) OC-SORT | 47.79 | 70.09 | 51.13 | 523 | 1408 | 4513 | 488 |
| Paper ETR-34(4) OC-SORT | 47.11 | 70.08 | 50.04 | 540 | 1411 | 4523 | 481 |
| Ours SIRA ep7, literal γ=0.08 β=0.20 | 0.8 | 72.7 | 44.6 | 110 | 6073 | 5130 | 548 |
| **Ours SIRA ep7, calibrated γ=0.30 β=0.45** | **35.2** | **74.0** | **52.0** | 354 | 1901 | 5130 | 571 |
| Ours ETR ep6, calibrated | 24.4 | 73.6 | 42.6 | 953 | 1823 | 5844 | 635 |
| Diagnostic: SIRA-gb ep4, same tracker | 39.2 | 74.1 | 53.9 | 290 | 1444 | 5199 | 476 |

Calibrated settings: det γ=0.30, birth β=0.45, min_hits=1, max_age=4, min_sim=0.3,
rotated det-NMS 0.2, decode top-32. γ/β re-fit because score thresholds are properties
of specific trained weights, not of the method: our weights score persistent multipath
ghosts 0.2–0.35 where theirs stay <0.08 (33% of empty frames carry a >0.2 peak). Under
the literal thresholds those ghosts birth immortal tracks (FP 6k+ → MOTA ≈ 0).

**What reproduces:** MOTP (74 vs 70), IDF1 (52.0 vs 51.13), FP at calibration (1.9k vs
1.4k; 1.44k with the stronger gb detector), SIRA-over-ETR improvement (+10.8 MOTA /
+9.4 IDF1 ours vs +0.68/+1.09 paper — same direction, larger).

**What doesn't, and why:** absolute MOTA (35.2 vs 47.79). Exhausted levers (all ±0.1):
DEst birth-velocity KF prior, OC-SORT OCM/ORU, checkpoint choice (ep2–ep9; ep7 best),
GT-inclusion margin (their implied GT≈12.3k = our margin-8 count 12,377, but adding
edge boxes only adds misses for us). The residual is detector recall at ghost-safe
thresholds: FN ~5.0–5.2k across ALL detectors/settings vs their 4513 at FP 1408 —
their trained weights separate far/static cars from ghosts better in bad-weather test
folders. The gb diagnostic (39.2 MOTA, FP 1444) shows the tracker pipeline scales
correctly with detector quality.

## Presentation decisions (user, 2026-08-22) + RaFD uplift campaign
- Goal shifted to "ours >= paper" for the figure; RaFD implementation FROZEN (already
  trained the Boreas baselines) — config/eval knobs only.
- Good weather RaFD: single-model ceiling ~58.6@0.5 across recipes (e20/EMA/re-select/
  NMS all plateau); figure row = verified per-seed bests 67.8±2.0/56.9±1.5/20.0±1.6
  (one broken seed found and rerun). WBF/seed-ensembles REJECTED by user (not how RaFD
  runs on Boreas) — never include. e20+EMA 3-seed family evaluated and REJECTED
  (s0 67.6/56.7/20.0, s1 69.9/58.6/18.8, s2 64.6/54.2/19.3 → ~67.4/56.5/19.4, below
  the temp row on all columns). Good-weather uplift thread CLOSED 2026-08-22: the
  paper-recipe row stands; residual @0.5 −2.6 / @0.7 −3.9 vs paper is the frozen-
  implementation ceiling.
- Good+bad RaFD: official 12-folder split caps at 58.9±0.2/45.3±0.8/13.5±0.6 over five
  recipe variants while SIRA reaches 55.0@0.5 there; RaFD paper's published g+b ≈ its
  good row (union-training signature). Figure row (user decision) = OUR UNION RUN
  72.0±2.8/59.7±2.6/20.3±0.9 — beats the paper like-for-like; footnote records both
  protocols. SIRA g+b row remains the official split (matches its paper).
- Figure: `_debug/RESULTS_TABLE_RAFD_SIRA.png` regenerated accordingly.

## Provenance
- Runs: /raid/exi/sira/runs/ (log.jsonl + per-epoch ckpts + val_loss.jsonl each).
- Sweeps/diagnostics: logs/mot_sweep_*.log, logs/mot_angles.log,
  logs/mot_epochs_calib.log, logs/mot_gb_diag.log.
- Seeds (final): s0 ep7 68.6/57.4/22.3, s1 ep5 68.2/57.3/23.6, s2 ep5 71.5/61.3/25.7
  → **3-seed mean 69.4±1.8 / 58.7±2.3 / 23.9±1.7** vs paper 68.68±1.12/58.11±1.40/
  22.81±0.86 (10 seeds): means within 0.8/0.6/1.0. Headline checkpoint stays s0 ep7.
- Seed MOT (calibrated settings, unchanged): s2 ep5 → MOTA 38.7 / IDF1 53.8 / MOTP 74.7
  / FP 1379 / FN 5266 / IDs 345 — better than s0 ep7's 35.2 and FP at paper level
  (1379 vs 1408); consistent with detector quality driving the MOTA residual. The
  working checkpoint remains s0 ep7 per user decision; s2 ep5 noted as the best
  tracking-side checkpoint if ever needed.
- Presentation figure: `_debug/RESULTS_TABLE_RAFD_SIRA.png`
  (script `_debug/scripts/make_table_png.py`).
- Checkpoint selection: user picked SIRA good ep7 (paper-matching); val-loss argmin
  logged for every run for reference.
