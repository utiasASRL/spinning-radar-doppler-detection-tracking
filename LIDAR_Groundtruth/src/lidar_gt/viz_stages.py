"""Compare the vehicle boxes at each fusion stage, side by side, for one frame.

Given a run folder (the tuning dir or its ``ps_ensemble_b`` subdir) the script
reads the MS3D label artifacts and renders the per-frame label states as BEV
panels:

  0. one random detector view        -> "Raw detection (<view>)"  one head x
                                         sweep x TTA result_veh.pkl, pre-fusion
  1. initial_pseudo_labels.pkl       -> "Initial labels (KBF fusion)"
  2. final_ps_dict.pkl  (all boxes)  -> "After temporal refinement"  (every box,
                                        all green)
  3. final_ps_dict.pkl               -> "After pos-threshold"  (kept green, the
                                        cls=-1 boxes the threshold rejected red)

`initial_pseudo_labels` is exactly the KBF-fused output, so "init label" and
"after fusion" are the same artifact. The raw-detection panel is read from the
detection sweep (``runs/<name>/ensemble_detections.txt``); --view-line / --seed
pin which view it shows.

The frame is changeable with --frame / --frame-id; by default we pick the busiest
frame (most kept boxes) so the stage-to-stage differences are most visible.

    python -m lidar_gt.viz_stages \
        --run /raid/exi/ms3d_workdir/boreas_route_full/tuning/baseline_36view_death_birth_dramatic

Run from the repo root in the `ms3d` conda env (needs pyboreas for the points).
"""
from __future__ import annotations
import argparse
import pickle
import random
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .boxes import Boxes
from .data import BoreasData
from .util.config import PipelineCfg

VEHICLE_CLS = 1  # OpenPCDet/MS3D cls id for Vehicle (sign encodes >=/< POS_TH)


def _resolve_artifacts(run: Path) -> Path:
    """Return the dir that actually holds final_ps_dict.pkl (run/ or run/ps_ensemble_b)."""
    for cand in (run, run / "ps_ensemble_b"):
        if (cand / "final_ps_dict.pkl").exists():
            return cand
    hits = list(run.rglob("final_ps_dict.pkl"))
    if hits:
        return hits[0].parent
    raise FileNotFoundError(f"no final_ps_dict.pkl under {run}")


def _load(path: Path, shift_z: float) -> dict:
    """{frame_id: (gt_boxes (N,9), cls_signs (N,))} for vehicle boxes only.

    Boxes are z-unshifted in place so camera projection is correct; the raw cls
    column (with its sign) is kept so we can split kept vs dropped boxes."""
    data = pickle.load(open(path, "rb"))
    out = {}
    for fid, e in data.items():
        gb = np.asarray(e["gt_boxes"], dtype=np.float64)
        if gb.shape[0]:
            gb = gb[np.abs(gb[:, 7]) == VEHICLE_CLS]
        gb = gb.copy()
        if gb.shape[0]:
            gb[:, 2] -= shift_z
        out[str(fid)] = gb
    return out


def _boxes(gb: np.ndarray) -> Boxes:
    if gb.shape[0] == 0:
        return Boxes.empty()
    return Boxes(gb[:, :7], scores=gb[:, 8], labels=["Vehicle"] * len(gb))


def _pick_raw_view(dets_txt: Path, line_idx: Optional[int], seed: Optional[int]):
    """Pick one detector view from ensemble_detections.txt -> (view_name, {fid: Boxes})."""
    lines = [ln.split(",")[0].strip() for ln in dets_txt.read_text().splitlines() if ln.strip()]
    i = line_idx if line_idx is not None else random.Random(seed).randrange(len(lines))
    pkl_pth = lines[i]
    view = Path(pkl_pth).parent.name          # e.g. gtft_v3_anchor_s1_notta
    data = pickle.load(open(pkl_pth, "rb"))
    by_fid = {}
    for fr in data:
        b = np.asarray(fr["boxes_lidar"], dtype=np.float64)
        names = np.asarray(fr["name"], dtype=object)
        veh = names == "Vehicle"
        by_fid[str(fr["frame_id"])] = Boxes(b[veh][:, :7], scores=np.asarray(fr["score"])[veh],
                                            labels=["Vehicle"] * int(veh.sum()))
    print(f"[viz] raw view: line {i}/{len(lines)-1}  -> {view}")
    return view, by_fid


def _report_rejected(neg: Boxes, pos_th: float):
    """Print confidence + size of each pos-threshold-rejected box, largest first."""
    if not len(neg):
        print("[viz] no boxes rejected by the pos-threshold"); return
    order = np.argsort(-neg.boxes[:, 3])  # by length (trucks first)
    print(f"[viz] {len(neg)} boxes rejected (score < POS_TH={pos_th}):  "
          f"score | l x w x h | range(m)")
    for i in order:
        x, y, _, l, w, h = neg.boxes[i, :6]
        tag = "  <-- TRUCK-sized" if l >= 7.0 else ""
        print(f"        {neg.scores[i]:.3f} | {l:4.1f} x {w:3.1f} x {h:3.1f} | "
              f"{np.hypot(x, y):5.1f}{tag}")


def _draw(ax, pts, kept: Boxes, dropped: Optional[Boxes], bev_lim: float, title: str):
    ax.scatter(pts[:, 0], pts[:, 1], s=0.2, c="0.55", linewidths=0)
    if dropped is not None and len(dropped):
        dropped.render_bev(ax, color="#ff4040", draw_heading=False)  # below POS_TH (cls=-1)
    kept.render_bev(ax, color="#00ff00", draw_score=True)
    ax.plot(0, 0, marker="x", color="red", markersize=8, mew=2)
    ax.set_xlim(-bev_lim, bev_lim); ax.set_ylim(-bev_lim, bev_lim)
    ax.set_aspect("equal"); ax.set_facecolor("black")
    ax.set_title(title, color="white", fontsize=22)
    ax.set_xticks([]); ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path,
                    help="run folder (tuning dir or its ps_ensemble_b subdir)")
    ap.add_argument("--config", type=Path,
                    default=Path("LIDAR_Groundtruth/configs/ensemble_b.yaml"),
                    help="pipeline YAML for data root/sequence + shift_coor")
    ap.add_argument("--frame", type=int, default=None,
                    help="frame index into the clip (default: busiest frame)")
    ap.add_argument("--frame-id", type=str, default=None,
                    help="explicit frame timestamp id (overrides --frame)")
    ap.add_argument("--dets-txt", type=Path, default=None,
                    help="ensemble_detections.txt (default: runs/<name>/ensemble_detections.txt)")
    ap.add_argument("--view-line", type=int, default=None,
                    help="line index of the detector view to show (default: random)")
    ap.add_argument("--seed", type=int, default=None, help="seed for the random view pick")
    ap.add_argument("--pos-th", type=float, default=None,
                    help="override the vehicle pos-threshold (re-cut the existing final "
                         "boxes by score; no MS3D re-run). Default: the config's POS_TH[0]")
    ap.add_argument("--bev-lim", type=float, default=80.0, help="BEV half-extent (m)")
    ap.add_argument("--out", type=Path, default=None,
                    help="output png (default: <run>/stage_compare_<frame_id>.png)")
    args = ap.parse_args()

    cfg = PipelineCfg.from_yaml(str(args.config))
    shift_z = float(cfg.fusion.get("shift_coor", 2.05))
    art = _resolve_artifacts(args.run)

    initial = _load(art / "initial_pseudo_labels.pkl", shift_z)
    final = _load(art / "final_ps_dict.pkl", shift_z)

    dets_txt = args.dets_txt or Path(cfg.runs_dir) / cfg.name / "ensemble_detections.txt"
    raw_view, raw = _pick_raw_view(dets_txt, args.view_line, args.seed)

    # pick the frame: explicit id > index > busiest (most kept boxes in final)
    if args.frame_id is not None:
        fid = str(args.frame_id)
    elif args.frame is not None:
        fid = sorted(final, key=int)[args.frame]
    else:
        fid = max(final, key=lambda k: int((final[k][:, 7] > 0).sum()) if len(final[k]) else 0)
    fidx = sorted(final, key=int).index(fid)
    print(f"[viz] frame_id={fid}  index={fidx}  (change with --frame {fidx} or --frame-id {fid})")

    fin = final.get(fid, np.zeros((0, 9)))
    raw_b = raw.get(fid, Boxes.empty())
    init_b = _boxes(initial.get(fid, np.zeros((0, 9))))
    fin_all = _boxes(fin)
    # kept/rejected split: by --pos-th score cut if given, else the pipeline's own
    # cls-sign (which baked in the config POS_TH). The score-cut path re-thresholds
    # the boxes already on disk — no MS3D re-run.
    pos_th = args.pos_th if args.pos_th is not None else float(cfg.fusion["PS_SCORE_TH"]["POS_TH"][0])
    if args.pos_th is not None:
        keep = fin[:, 8] >= pos_th if len(fin) else np.zeros(0, bool)
    else:
        keep = fin[:, 7] > 0 if len(fin) else np.zeros(0, bool)
    fin_pos = _boxes(fin[keep]) if len(fin) else Boxes.empty()
    fin_neg = _boxes(fin[~keep]) if len(fin) else Boxes.empty()
    print(f"[viz] boxes  raw({raw_view})={len(raw_b)}  init(fusion)={len(init_b)}  "
          f"temporal_all={len(fin_all)} (kept={len(fin_pos)}, rejected={len(fin_neg)})  "
          f"final={len(fin_pos)}  [POS_TH={pos_th}]")
    _report_rejected(fin_neg, pos_th)

    data = BoreasData(cfg.data.root, cfg.data.sequence, deskew=cfg.data.deskew)
    pts = data.points(fid)

    fig, axes = plt.subplots(1, 4, figsize=(32, 8), dpi=110)
    _draw(axes[0], pts, raw_b, None, args.bev_lim,
          f"1. Raw detection: {raw_view}  ({len(raw_b)})")
    _draw(axes[1], pts, init_b, None, args.bev_lim,
          f"2. Initial labels / KBF fusion  ({len(init_b)})")
    _draw(axes[2], pts, fin_all, None, args.bev_lim,
          f"3. After temporal refinement  ({len(fin_all)})")
    _draw(axes[3], pts, fin_pos, fin_neg, args.bev_lim,
          f"4. After pos-threshold={pos_th}  (kept {len(fin_pos)}, red rejected {len(fin_neg)})")
    fig.suptitle(f"{cfg.data.sequence}   frame {fid} (idx {fidx})",
                 color="white", fontsize=30, weight="bold")
    fig.patch.set_facecolor("black")
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out = args.out or (art / f"stage_compare_{fid}_posth{pos_th}.png")
    fig.savefig(out, facecolor="black", bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] wrote {out}")


if __name__ == "__main__":
    main()
