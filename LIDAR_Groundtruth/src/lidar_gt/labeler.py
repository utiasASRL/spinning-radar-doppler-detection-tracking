"""Labeler — turn detector predictions into ground-truth-quality labels.

Two strategies behind one interface (`label(data, frame_ids) -> {fid: Boxes}`):

  SingleDetectorLabeler  — one detector, optionally tracked (e.g. FT + SimpleTrack).
  MS3DEnsembleLabeler    — fuse many detectors via MS3D (ensemble_kbf -> tracks ->
                           temporal_refinement), then optional tracker + refiner.
                           The MS3D ps_config + ensemble_detections.txt are written
                           EPHEMERALLY to a scratch run dir (never committed); the
                           experiment YAML is the only source of truth.
"""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence
import subprocess
from pathlib import Path
import numpy as np
import yaml

from .boxes import Boxes
from .detectors import Detector, _from_ms3d_pkl
from .tracking import SimpleTracker


class SingleDetectorLabeler:
    def __init__(self, detector: Detector, tracker: Optional[SimpleTracker] = None):
        self.detector, self.tracker = detector, tracker

    def label(self, data, frame_ids: Sequence[str]) -> Dict[str, Boxes]:
        preds = {f: self.detector.predict(f) for f in frame_ids}
        if self.tracker is not None:
            poses = {f: data.pose(f) for f in frame_ids}
            preds = self.tracker.track(frame_ids, preds, poses)
        return preds


class MS3DEnsembleLabeler:
    """Fuse detector sources through MS3D. `sources` is a list of dicts:
    {model, weight, trust} where `trust` (optional) replicates the source N times
    so it survives DISCARD=N alone (the per-source-DISCARD trick)."""

    def __init__(self, sources: List[dict], fusion: dict, data_config: str,
                 ms3d_root: str, registry: str = "configs/models.yaml",
                 tracker: Optional[SimpleTracker] = None, refiner: Optional[dict] = None,
                 run_dir: str = "runs", name: str = "ms3d_ensemble"):
        self.sources, self.fusion = sources, fusion
        self.data_config, self.ms3d_root = data_config, Path(ms3d_root)
        self.registry, self.tracker, self.refiner = registry, tracker, refiner
        self.run_dir = Path(run_dir) / name
        self.name = name

    def _ensemble_lines(self) -> List[str]:
        reg = yaml.safe_load(open(self.registry))
        lines = []
        for s in self.sources:
            path = reg[s["model"]]["path"]; w = s.get("weight", 1)
            lines += [f"{path},{w},{w},{w}"] * int(s.get("trust", 1))
        return lines

    def _run_fusion(self) -> str:
        """Write ephemeral configs, run MS3D stages, return final_ps_dict.pkl path."""
        cfgd = self.run_dir / "cfgs"; psl = self.run_dir / "ps_labels"
        cfgd.mkdir(parents=True, exist_ok=True); psl.mkdir(parents=True, exist_ok=True)
        ens = cfgd / "ensemble_detections.txt"
        ens.write_text("\n".join(self._ensemble_lines()) + "\n")
        base = yaml.safe_load(open(self.fusion["base_ps_config"]))
        base.update({"DETS_TXT": str(ens), "SAVE_DIR": str(psl), "DATA_CONFIG_PATH": self.data_config})
        base["ENSEMBLE_KBF"]["DISCARD"] = self.fusion.get("discard", [4, 4, 2])
        base["PS_SCORE_TH"]["POS_TH"] = self.fusion.get("pos_th", [0.8, 0.7, 0.5])
        ps = cfgd / "ps_config.yaml"; ps.write_text(yaml.dump(base, sort_keys=False))
        py = self.fusion.get("python", "python")
        stages = [["ensemble_kbf.py"], ["generate_tracks.py", "--cls_id", "1"],
                  ["generate_tracks.py", "--cls_id", "1", "--static_veh"],
                  ["generate_tracks.py", "--cls_id", "2"], ["temporal_refinement.py"]]
        log = open(self.run_dir / "fusion.log", "w")
        for st in stages:
            rc = subprocess.run([py, st[0], "--ps_cfg", str(ps), *st[1:]],
                                cwd=str(self.ms3d_root / "tools"), stdout=log, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                raise RuntimeError(f"MS3D stage {st[0]} failed (rc={rc}); see {self.run_dir/'fusion.log'}")
        return str(psl / "final_ps_dict.pkl")

    def label(self, data, frame_ids: Sequence[str]) -> Dict[str, Boxes]:
        preds = _from_ms3d_pkl(self._run_fusion(), shift_z=2.0)
        preds = {f: preds.get(f, Boxes.empty()) for f in frame_ids}
        if self.tracker is not None:
            preds = self.tracker.track(frame_ids, preds, {f: data.pose(f) for f in frame_ids})
        if self.refiner and self.refiner.get("xyz"):
            from lidar_gt.postprocess.classical_track_refiner import refine_tracked_preds  # reuse
            preds = _refine_xyz(preds, self.refiner.get("smoothing", 0.02))
        return preds


def _refine_xyz(preds: Dict[str, Boxes], smoothing: float) -> Dict[str, Boxes]:
    """Smooth each track's x,y,z along time with a light spline (yaw/size untouched)."""
    # group box references by track id
    seqs: Dict[int, list] = {}
    order = sorted(preds, key=lambda s: int(s) if str(s).isdigit() else hash(s))
    for f in order:
        b = preds[f]
        for i, tid in enumerate(b.track_ids):
            if tid >= 0:
                seqs.setdefault(int(tid), []).append((f, i))
    from scipy.interpolate import UnivariateSpline
    for tid, refs in seqs.items():
        if len(refs) < 4:
            continue
        t = np.array([int(f) for f, _ in refs], dtype=np.float64); t = (t - t[0]) * 1e-6
        for axis in range(3):
            vals = np.array([preds[f].boxes[i, axis] for f, i in refs])
            try:
                sp = UnivariateSpline(t, vals, s=smoothing * len(t)); sm = sp(t)
            except Exception:
                continue
            for (f, i), v in zip(refs, sm):
                preds[f].boxes[i, axis] = v
    return preds
