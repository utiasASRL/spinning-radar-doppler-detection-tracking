"""Experiment config schema — one YAML per run, deserialized into dataclasses.

This is the single source of truth for a run; the CLI builds the pipeline from it.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional
import yaml


@dataclass
class DataCfg:
    root: str = "/raid/exi/"
    clip: str = "boreas-objects-v1"
    start_ts: Optional[int] = None
    end_ts: Optional[int] = None
    label_folder: str = "labels_detection"
    require_gt: bool = False
    frame_range: Optional[List[int]] = None      # [i0, i1] indices into frame_ids()


@dataclass
class LabelerCfg:
    strategy: str = "single"                      # "single" | "ms3d_ensemble"
    model: Optional[str] = None                   # single: registry model name
    sources: List[dict] = field(default_factory=list)   # ensemble: [{model,weight,trust}]
    fusion: dict = field(default_factory=dict)    # ensemble: {discard,pos_th,base_ps_config,...}
    tracker: Optional[dict] = None                # {dist_threshold,min_birth_score,max_age,track_class}
    refiner: Optional[dict] = None                # {xyz:bool, smoothing}


@dataclass
class EvalCfg:
    classes: List[str] = field(default_factory=lambda: ["Car"])
    tracking: bool = True
    track_min_score: float = 0.5


@dataclass
class VideoCfg:
    panels: List[str] = field(default_factory=lambda: ["camera", "bev"])
    fps: int = 10
    score_thr: float = 0.3
    bev_lim: float = 80.0
    overlay_gt: bool = False          # overlay GT (green) vs pred (blue); needs labelled data
    classes: Optional[List[str]] = None   # render only these classes (None=all); e.g. [Vehicle, Car]
    out: Optional[str] = None


@dataclass
class ExperimentCfg:
    name: str
    data: DataCfg = field(default_factory=DataCfg)
    labeler: LabelerCfg = field(default_factory=LabelerCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    video: VideoCfg = field(default_factory=VideoCfg)

    @classmethod
    def from_yaml(cls, path: str) -> "ExperimentCfg":
        d = yaml.safe_load(open(path))
        return cls(
            name=d["name"],
            data=DataCfg(**d.get("data", {})),
            labeler=LabelerCfg(**d.get("labeler", {})),
            eval=EvalCfg(**d.get("eval", {})),
            video=VideoCfg(**d.get("video", {})),
        )
