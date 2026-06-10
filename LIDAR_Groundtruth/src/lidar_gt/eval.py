"""Evaluator — score predicted Boxes against GT Boxes.

Detection: pyboreas `eval_class` (KITTI-style 3D mAP, Car/Ped/Cyc, the canonical
Boreas metric). Tracking: py-motmetrics (MOTA/IDF1/IDsw/...), which pyboreas has
no equivalent for. Both consume the common per-frame {frame_id: Boxes} dicts.
"""
from __future__ import annotations
from typing import Dict, Sequence
import numpy as np

from .boxes import Boxes
from .util.geometry import bev_iou

# Our detectors say "Vehicle"; pyboreas/GT say "Car". GT "Misc" is the large-vehicle
# class (median 8.7m) and pairs with predicted "Truck" — kept separate from Car so
# detected trucks don't count as Car false positives.
_LABEL_NORM = {"Vehicle": "Car", "Car": "Car", "Truck": "Truck", "Misc": "Truck",
               "Pedestrian": "Pedestrian", "Cyclist": "Cyclist"}


def _normalize(b: Boxes) -> Boxes:
    lab = np.array([_LABEL_NORM.get(str(x), str(x)) for x in b.labels], dtype=object)
    return Boxes(b.boxes, b.scores, lab, b.track_ids)


class Evaluator:
    def __init__(self, classes: Sequence[str] = ("Car",)):
        self.classes = tuple(classes)

    # ---- detection: pyboreas 3D mAP ----------------------------------------
    def detection(self, gt: Dict[str, Boxes], pred: Dict[str, Boxes]) -> dict:
        from pyboreas.eval.detection import eval_class, BOX3D, MIN_OVERLAP
        min_overlap = {"Truck": 0.5, **MIN_OVERLAP}   # pyboreas has no Truck entry
        frames = [f for f in gt if f in pred]
        gt_list = [_normalize(gt[f]).to_pyboreas() for f in frames]
        det_list = [_normalize(pred[f]).to_pyboreas() for f in frames]
        out = {}
        for cls in self.classes:
            _, mAP = eval_class(cls, gt_list, det_list, BOX3D, min_overlap)
            out[cls] = {"mAP": float(mAP), "iou_thr": min_overlap[cls], "n_frames": len(frames)}
        return out

    # ---- tracking: py-motmetrics -------------------------------------------
    def tracking(self, gt: Dict[str, Boxes], pred: Dict[str, Boxes],
                 iou_thr: float = 0.5, min_score: float = 0.5) -> dict:
        import motmetrics as mm
        frames = sorted(set(gt) & set(pred), key=lambda s: int(s) if s.isdigit() else hash(s))
        out = {}
        for cls in self.classes:
            acc = mm.MOTAccumulator(auto_id=True)
            for f in frames:
                g = _normalize(gt[f]).filter_by_class([cls])
                p = _normalize(pred[f]).filter_by_class([cls]).filter_by_score(min_score)
                oids, hids = g.track_ids, p.track_ids
                if len(g) and len(p):
                    iou = bev_iou(g.corners_bev(), p.corners_bev())
                    cost = 1.0 - iou
                    cost[iou < iou_thr] = np.nan
                else:
                    cost = np.empty((len(g), len(p)))
                acc.update(list(oids), list(hids), cost)
            mh = mm.metrics.create()
            names = ["mota", "motp", "idf1", "num_switches", "num_fragmentations",
                     "mostly_tracked", "partially_tracked", "mostly_lost",
                     "num_false_positives", "num_misses", "num_objects"]
            s = mh.compute(acc, metrics=names, name=cls).iloc[0]
            out[cls] = {"MOTA": float(s["mota"]), "MOTP": float(s["motp"]),
                        "IDF1": float(s["idf1"]), "ID_switches": int(s["num_switches"]),
                        "Fragmentations": int(s["num_fragmentations"]),
                        "MT": int(s["mostly_tracked"]), "PT": int(s["partially_tracked"]),
                        "ML": int(s["mostly_lost"]), "FP": int(s["num_false_positives"]),
                        "FN": int(s["num_misses"]), "n_gt": int(s["num_objects"])}
        return out

    def evaluate(self, gt: Dict[str, Boxes], pred: Dict[str, Boxes],
                 do_tracking: bool = True, **trk_kw) -> dict:
        res = {"detection": self.detection(gt, pred)}
        if do_tracking:
            res["tracking"] = self.tracking(gt, pred, **trk_kw)
        return res
