"""Detector — turn one model's raw prediction files into per-frame Boxes.

Hides the format zoo (OpenPCDet/MS3D result.pkl, MS3D final_ps_dict, per-frame
JSON) behind one interface: `Detector.predict(frame_id) -> Boxes`. A model
registry (configs/models.yaml) maps a model name to {format, path, kwargs}.
No fusion, no tracking, no GT — that's the Labeler's job.
"""
from __future__ import annotations
import glob
import json
import pickle
from typing import Dict
import numpy as np

from .boxes import Boxes

CLS_ID_TO_NAME = {1: "Vehicle", 2: "Pedestrian", 3: "Cyclist"}


def _from_openpcdet_pkl(path: str, shift_z: float = 0.0) -> Dict[str, Boxes]:
    """OpenPCDet/MS3D result.pkl: list of {frame_id, boxes_lidar (N,7+), score, name}."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    out = {}
    for fr in data:
        b = np.asarray(fr["boxes_lidar"], dtype=np.float64)[:, :7].copy()
        if shift_z:
            b[:, 2] -= shift_z
        out[str(fr["frame_id"])] = Boxes(b, scores=fr.get("score"), labels=fr.get("name"))
    return out


def _from_ms3d_pkl(path: str, shift_z: float = 2.05) -> Dict[str, Boxes]:
    """MS3D final_ps_dict: {fid: {gt_boxes (N,9 [x,y,z,l,w,h,yaw,cls,score]), track_ids}}.

    ps_dict boxes are stored in the SHIFT_COOR-shifted frame; shift_z must match
    the SHIFT_COOR of the fusion run that produced the pkl (2.05 since 2026-06-10;
    older artifacts used 2.0 — pass shift_z: 2.0 via registry kwargs for those)."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    out = {}
    for fid, e in data.items():
        gb = np.asarray(e["gt_boxes"], dtype=np.float64)
        if gb.shape[0] == 0:
            out[str(fid)] = Boxes.empty(); continue
        b = gb[:, :7].copy(); b[:, 2] -= shift_z
        names = [CLS_ID_TO_NAME.get(int(abs(c)), "Vehicle") for c in gb[:, 7]]
        out[str(fid)] = Boxes(b, scores=gb[:, 8], labels=names, track_ids=e.get("track_ids"))
    return out


def _from_per_frame_json(path: str) -> Dict[str, Boxes]:
    """Directory of <frame_id>.json: {frame, bboxes_3d, scores_3d, labels_3d, track_ids}."""
    out = {}
    for fp in glob.glob(f"{path}/*.json"):
        j = json.load(open(fp))
        b = np.array(j["bboxes_3d"], dtype=np.float64) if j["bboxes_3d"] else np.zeros((0, 7))
        labels = [CLS_ID_TO_NAME.get(int(l) + 1, "Vehicle") for l in j.get("labels_3d", [])]
        out[str(j["frame"])] = Boxes(b, scores=j.get("scores_3d") or None,
                                     labels=labels or None, track_ids=j.get("track_ids"))
    return out


LOADERS = {"openpcdet_pkl": _from_openpcdet_pkl, "ms3d_pkl": _from_ms3d_pkl,
           "per_frame_json": _from_per_frame_json}


class Detector:
    def __init__(self, name: str, fmt: str, path: str, **kwargs):
        if fmt not in LOADERS:
            raise ValueError(f"unknown detector format {fmt!r}; have {list(LOADERS)}")
        self.name, self.fmt, self.path, self.kwargs = name, fmt, path, kwargs
        self._cache: Dict[str, Boxes] = None

    def predict_all(self) -> Dict[str, Boxes]:
        if self._cache is None:
            self._cache = LOADERS[self.fmt](self.path, **self.kwargs)
        return self._cache

    def predict(self, frame_id: str) -> Boxes:
        return self.predict_all().get(str(frame_id), Boxes.empty())

    @classmethod
    def from_registry(cls, name: str, registry: str = "configs/models.yaml") -> "Detector":
        import yaml
        spec = yaml.safe_load(open(registry))[name]
        return cls(name, spec["format"], spec["path"], **spec.get("kwargs", {}))
