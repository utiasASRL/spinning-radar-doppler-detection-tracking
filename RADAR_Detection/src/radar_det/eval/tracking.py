"""Tracking metrics for radar: MOTA / IDF1 / IDsw via lidar_gt, plus velocity MAE.

MOTA and friends come from `lidar_gt.eval.Evaluator.tracking`, which takes plain
{frame: Boxes} with track ids and makes no sensor assumption -- so it is reused verbatim
rather than reimplemented. Only MAE_V is new here, because the standard MOT suite has no
velocity metric.

The GT is our own lidar-derived pseudo-label transferred into the radar frame, so these
numbers measure how much lidar-derived tracking survives radar-only detection. That is a
meaningful transfer measurement, NOT agreement with human truth, and should never be
written up as the latter.

    python -m radar_det.eval.tracking --pred tracks.csv --gt gt_radar.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

import numpy as np

from lidar_gt.boxes import Boxes
from lidar_gt.eval import Evaluator
from lidar_gt.util.geometry import bev_iou


def load(path: str, negate_yaw: bool):
    """-> {frame: Boxes} with track ids and velocities."""
    by = defaultdict(list)
    with open(path) as f:
        c = {h: i for i, h in enumerate(next(f).rstrip("\n").split(","))}
        for line in f:
            if not line.strip():
                continue
            q = line.rstrip("\n").split(",")
            yaw = float(q[c["yaw"]])
            by[q[c["frame"]]].append(
                [float(q[c[k]]) for k in ("x", "y", "z", "l", "w", "h")]
                + [-yaw if negate_yaw else yaw, float(q[c["score"]]),
                   float(q[c["track_id"]]),
                   float(q[c["vx"]]) if "vx" in c else 0.0,
                   float(q[c["vy"]]) if "vy" in c else 0.0])
    out = {}
    for fid, rows in by.items():
        a = np.array(rows, dtype=float)
        out[fid] = Boxes(a[:, :7], scores=a[:, 7], labels=["Vehicle"] * len(a),
                         track_ids=a[:, 8].astype(np.int64), velocities=a[:, 9:11])
    return out


def pad_union(gt, pred):
    """Pad both {frame: Boxes} dicts to the union of their frames with empty Boxes.

    The evaluator iterates set(gt) & set(pred); without padding, a frame where the
    tracker output nothing silently drops its GT boxes (biasing FN down for sparse
    trackers -- SIRA lost 4,765 of 852,000 GT boxes), and a prediction on a GT-empty
    frame escapes FP counting. After padding, the intersection IS the union: n_gt
    equals the full GT box count for every lane, FPs are counted everywhere.
    """
    empty = lambda: Boxes(np.zeros((0, 7)), scores=np.zeros(0), labels=[],
                          track_ids=np.zeros(0, np.int64), velocities=np.zeros((0, 2)))
    for f in set(gt) | set(pred):
        gt.setdefault(f, empty())
        pred.setdefault(f, empty())
    return gt, pred


def velocity_mae(gt, pred, iou_thr: float = 0.5):
    """MAE between matched GT/pred velocity vectors, using the same IoU gate as MOTA.

    Greedy best-IoU matching per frame: motmetrics owns the identity-aware assignment for
    MOTA, but reproducing it here would couple this to its internals for no gain -- the
    velocity error of a box does not depend on which of two overlapping candidates the
    Hungarian step picked.
    """
    errs, spd = [], []
    for f in sorted(set(gt) & set(pred)):
        g, p = gt[f], pred[f]
        if len(g) == 0 or len(p) == 0 or g.velocities is None or p.velocities is None:
            continue
        iou = bev_iou(g.corners_bev(), p.corners_bev())
        used = set()
        for gi in range(len(g)):
            order = np.argsort(-iou[gi])
            for pi in order:
                if iou[gi, pi] < iou_thr:
                    break
                if pi in used:
                    continue
                used.add(int(pi))
                errs.append(np.linalg.norm(g.velocities[gi] - p.velocities[pi]))
                spd.append(np.linalg.norm(g.velocities[gi]))
                break
    if not errs:
        return {}
    e, s = np.array(errs), np.array(spd)
    return {"MAE_V": float(e.mean()), "median_V_err": float(np.median(e)),
            "n_matched": int(len(e)), "gt_speed_mean": float(s.mean()),
            "MAE_V_rel": float(e.mean() / max(s.mean(), 1e-6))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    # both files are written in the transfer CSV's negated-yaw convention
    gt, pred = load(a.gt, negate_yaw=True), load(a.pred, negate_yaw=True)
    pad_union(gt, pred)                     # evaluate every GT frame + pred-only frames
    res = Evaluator(classes=("Car",)).tracking(gt, pred, iou_thr=a.iou_thr,
                                               min_score=a.min_score)
    out = {"tag": a.tag, "pred": a.pred, "gt": a.gt, "iou_thr": a.iou_thr,
           "min_score": a.min_score, "tracking": res["Car"],
           "velocity": velocity_mae(gt, pred, a.iou_thr)}
    t, v = out["tracking"], out["velocity"]
    print(f"  {a.tag or 'result'}:")
    print(f"    MOTA {t['MOTA']:.4f}  IDF1 {t['IDF1']:.4f}  MOTP {t['MOTP']:.4f}  "
          f"IDsw {t['ID_switches']}  Frag {t['Fragmentations']}")
    print(f"    FP {t['FP']}  FN {t['FN']}  n_gt {t['n_gt']}  "
          f"MT {t['MT']} PT {t['PT']} ML {t['ML']}")
    if v:
        print(f"    MAE_V {v['MAE_V']:.3f} m/s  (median {v['median_V_err']:.3f}, "
              f"{v['n_matched']} matched, GT mean speed {v['gt_speed_mean']:.2f})")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=2)
        print(f"    -> {a.out}")


if __name__ == "__main__":
    sys.exit(main())
