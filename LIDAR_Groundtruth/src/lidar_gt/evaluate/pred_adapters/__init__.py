"""Adapters from various model output formats into the common eval schema.

Each adapter implements:
    def load(path: str, **kwargs) -> Dict[str, dict]

returning {frame_id_str: {'boxes', 'scores', 'classes', 'track_ids'}}.

The class-name normaliser is shared so every adapter speaks the same canonical
class vocabulary {'Car', 'Pedestrian', 'Cyclist', 'Misc'} regardless of what
the upstream model emits.
"""
from __future__ import annotations

# Canonical class set (matches the boreas-objects-v1 GT labels).
CANONICAL_CLASSES = ("Car", "Pedestrian", "Cyclist", "Misc")


def normalize_class(name) -> str:
    """Map any vendor class name (Waymo, nuScenes, KITTI, MS3D int IDs) to a
    canonical Boreas class. Anything we can't recognise is treated as 'Misc'
    so it's ignored at eval time."""
    import numpy as _np
    if name is None:
        return "Misc"
    # MS3D uses signed numeric class IDs (Python int/float OR numpy scalars).
    if isinstance(name, (int, float, _np.integer, _np.floating)):
        cid = int(abs(name))
        return {1: "Car", 2: "Pedestrian", 3: "Cyclist"}.get(cid, "Misc")
    n = str(name).strip().lower()
    # str(np.float32(1.0)) -> "1.0" — handle numeric-as-string just in case
    try:
        cid = int(abs(float(n)))
        return {1: "Car", 2: "Pedestrian", 3: "Cyclist"}.get(cid, "Misc")
    except (ValueError, TypeError):
        pass
    if n in {"car", "vehicle", "truck", "bus", "trailer", "construction_vehicle"}:
        return "Car"
    if n in {"pedestrian", "person", "ped"}:
        return "Pedestrian"
    if n in {"cyclist", "bicycle", "motorcycle", "biker"}:
        return "Cyclist"
    return "Misc"


def load(format: str, path: str, **kwargs):
    """Dispatch by `format` string. Single entry point used by the runner."""
    if format == "ms3d_pkl":
        from . import ms3d_pkl
        return ms3d_pkl.load(path, **kwargs)
    if format == "per_frame_json":
        from . import per_frame_json
        return per_frame_json.load(path, **kwargs)
    if format == "openpcdet_pkl":
        from . import openpcdet_pkl
        return openpcdet_pkl.load(path, **kwargs)
    raise ValueError(f"unknown pred format {format!r}")
