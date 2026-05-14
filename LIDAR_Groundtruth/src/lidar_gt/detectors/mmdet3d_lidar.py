"""mmdet3d LidarDet3DInferencer wrapper. One adapter handles every entry in the
model registry — the spec tells it which config + weights to load.

The point cloud feeding step has one wrinkle: KITTI configs expect 4-feat
(x,y,z,intensity), nuScenes/Waymo expect 5-feat (x,y,z,intensity,sweep_time or
ring). Boreas .bin is 6-feat (x,y,z,intensity,ring,time). We slice/repack to
whatever the model wants and write a temp .bin so the inferencer's file loader
works unchanged.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import List, Optional


import numpy as np

from .base import Detections, Detector
from .registry import MODELS, ModelSpec, get as registry_get


def _resolve_paths(spec: ModelSpec, mmdet3d_root: Path, weights_dir: Path):
    config_abs = (mmdet3d_root / spec.config_path).resolve()
    if not config_abs.is_file():
        raise FileNotFoundError(f"Config not found: {config_abs}")
    weights_abs = (weights_dir / spec.weights_filename).resolve()
    return config_abs, weights_abs


def _ensure_weights(spec: ModelSpec, weights_abs: Path) -> Path:
    if weights_abs.is_file():
        return weights_abs
    weights_abs.parent.mkdir(parents=True, exist_ok=True)
    tmp = weights_abs.with_suffix(weights_abs.suffix + ".part")
    print(f"[mmdet3d] downloading weights for {spec.name} -> {weights_abs}")
    import urllib.request
    urllib.request.urlretrieve(spec.weights_url, str(tmp))
    tmp.rename(weights_abs)
    return weights_abs


def _write_points_temp(points: np.ndarray, name: str = "frame.bin") -> Path:
    """Write a pre-prepared (N, target_dim) float32 array to a temp .bin and
    return the path. Used when the pipeline already accumulated multi-sweep
    points (already intensity-normalized + time-delta'd)."""
    tmp = Path(tempfile.mkdtemp(prefix="lidargt_pcd_")) / name
    points.astype(np.float32, copy=False).tofile(str(tmp))
    return tmp


def _adapt_points(boreas_bin: Path, target_dim: int) -> Path:
    """Read Boreas 6-feat .bin, slice/pad to target_dim, write a temp .bin.

    target_dim is the file's `load_dim` — how many floats per point the model's
    config expects to read.
      4 -> (x,y,z,intensity)                                     KITTI
      5 -> (x,y,z,intensity,sweep_time=0)                        nuScenes
      6 -> (x,y,z,intensity,elongation=0,timestamp=0)            Waymo
    Intensity is rescaled from Boreas 0..255 to 0..1.
    """
    pts = np.fromfile(str(boreas_bin), dtype=np.float32).reshape(-1, 6)
    n = pts.shape[0]
    xyz = pts[:, :3]
    intensity = (pts[:, 3:4] / 255.0).astype(np.float32)
    zero = np.zeros((n, 1), dtype=np.float32)
    if target_dim == 4:
        out = np.concatenate([xyz, intensity], axis=1)
    elif target_dim == 5:
        out = np.concatenate([xyz, intensity, zero], axis=1)
    elif target_dim == 6:
        out = np.concatenate([xyz, intensity, zero, zero], axis=1)
    else:
        raise ValueError(f"unsupported target_dim {target_dim}")

    tmp = Path(tempfile.mkdtemp(prefix="lidargt_pcd_")) / boreas_bin.name
    out.astype(np.float32).tofile(str(tmp))
    return tmp


class MMDet3DLidarDetector(Detector):
    """Wraps mmdet3d.apis.LidarDet3DInferencer for any model in the registry."""

    def __init__(
        self,
        model_name: str,
        mmdet3d_root: str | Path,
        weights_dir: str | Path,
        device: str = "cuda:0",
        class_names: Optional[List[str]] = None,
    ):
        self.spec = registry_get(model_name)
        self.name = self.spec.name
        self.mmdet3d_root = Path(mmdet3d_root).resolve()
        self.weights_dir = Path(weights_dir).resolve()
        self.device = device

        config_abs, weights_abs = _resolve_paths(self.spec, self.mmdet3d_root, self.weights_dir)
        weights_abs = _ensure_weights(self.spec, weights_abs)

        # Lazy import — keeps registry inspectable without mmdet3d installed.
        from mmdet3d.apis import LidarDet3DInferencer
        from mmdet3d.structures import Box3DMode

        # mmdet3d resolves config relative to its own repo; chdir for the load.
        cwd = os.getcwd()
        os.chdir(self.mmdet3d_root)
        try:
            self._inferencer = LidarDet3DInferencer(
                model=str(config_abs), weights=str(weights_abs), device=device,
            )
        finally:
            os.chdir(cwd)

        # Some project-level models (BEVFusion) emit Det3DDataSample without
        # `box_mode_3d`, which the base inferencer's postprocess requires. Wrap
        # forward() to set it when missing.
        _orig_forward = self._inferencer.forward
        def _patched_forward(*a, **kw):
            preds = _orig_forward(*a, **kw)
            for p in preds:
                if not hasattr(p, "box_mode_3d"):
                    p.box_mode_3d = Box3DMode.LIDAR
            return preds
        self._inferencer.forward = _patched_forward

        # Class names: try to read from inferencer's metainfo, else use override.
        self.class_names: List[str] = (
            class_names
            or list(getattr(self._inferencer, "model", None).dataset_meta.get("classes", []))
            if hasattr(self._inferencer, "model")
            else (class_names or [])
        )

    def __call__(self,
                 points_path: str | Path | None = None,
                 points: Optional[np.ndarray] = None) -> Detections:
        """Run inference. Provide either `points_path` (will be adapted from
        Boreas 6-feat) or `points` (pre-prepared (N, load_dim) array, e.g. from
        multi-sweep accumulation)."""
        if points is not None:
            adapted = _write_points_temp(points, name="frame.bin")
        else:
            if points_path is None:
                raise ValueError("must provide points_path or points")
            adapted = _adapt_points(Path(points_path), target_dim=self.spec.load_dim)
        cwd = os.getcwd()
        os.chdir(self.mmdet3d_root)
        try:
            result = self._inferencer(
                inputs=dict(points=str(adapted)),
                no_save_vis=True, no_save_pred=True, show=False,
                return_datasamples=False,
            )
        finally:
            os.chdir(cwd)
            try:
                adapted.unlink(missing_ok=True)
                adapted.parent.rmdir()
            except OSError:
                pass

        # `result["predictions"]` is a list (one per input); first entry has
        # bboxes_3d, scores_3d, labels_3d as lists.
        pred = result["predictions"][0]
        bboxes_raw = np.asarray(pred["bboxes_3d"], dtype=np.float32)
        scores = np.asarray(pred["scores_3d"], dtype=np.float32)
        labels = np.asarray(pred["labels_3d"], dtype=np.int64)
        # nuScenes/Waymo CenterPoint emits 9-DoF (xyz, dxyz, yaw, vx, vy);
        # KITTI emits 7-DoF. Truncate to the leading 7 cols either way.
        n = scores.shape[0]
        if n == 0:
            bboxes = np.zeros((0, 7), dtype=np.float32)
        else:
            cols = bboxes_raw.size // n
            bboxes = bboxes_raw.reshape(n, cols)[:, :7]
        names: Optional[List[str]] = None
        if self.class_names:
            names = [self.class_names[i] if 0 <= i < len(self.class_names) else str(i)
                     for i in labels]
        return Detections(bboxes_3d=bboxes, scores=scores, labels=labels, label_names=names)


def list_registry_str() -> str:
    from .registry import list_models
    return list_models()
