"""Pipeline config — one YAML per run, deserialized into dataclasses.

This is the single source of truth for the FT MS3D Ensemble GT-labeling pipeline. The
CLI builds every stage (dataset build -> detection -> fusion -> render -> eval)
from it; nothing about the run lives in scratch scripts. See
``configs/zfull/zfull_ms3d.yaml`` for the production values and the README for what each
field tunes.

A YAML may also carry a ``sequences:`` list of ``<region>/<sequence>`` entries; it
then describes one run PER sequence (``all_from_yaml``), with ``{sequence}`` and
``{region}`` substituted into every path. See ``configs/zfull/zfull_ms3d.yaml``.
"""
from __future__ import annotations
import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
import yaml


def _expand(obj, token: str, val: str):
    """Recursively replace `token` with `val` in every string leaf of a parsed
    YAML structure. Used so one `experiment_name` field can drive save_dir/out."""
    if isinstance(obj, str):
        return obj.replace(token, val)
    if isinstance(obj, dict):
        return {k: _expand(v, token, val) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand(v, token, val) for v in obj]
    return obj


@dataclass
class DataCfg:
    """The Boreas clip to label (and, for `evaluate`, the labelled clip)."""
    root: str = "/raid/exi/"
    sequence: str = "boreas-2024-12-04-11-45"
    frame_range: Optional[List[int]] = None      # [i0, i1] indices into frame_ids()
    rotate_deg: float = 0.0                       # rotate the cloud +deg CCW about z before detect/fuse (vehicle-align);
                                                  # final_ps stays in this frame, render/eval undo it (downstream radar rotates -deg)
    ego_rect: Optional[List[float]] = None        # [x0,x1,y0,y1] ego footprint IN THE ROTATED detection frame; drop boxes centred here
    ego_strip_neg_only: bool = True               # final_ps ego strip: drop only cls<0 (below-PS_TH) boxes, keep confident ones
    deskew: bool = True                           # BoreasData.points() remove_motion: true = deskew each sweep to its
                                                  # midpoint ts; false = keep the raw distorted sweep (no remove_motion)


@dataclass
class MS3DCfg:
    """The vendored MS3D install — the only machine-specific dependency. We call
    MS3D's tools as a black box. The submodule is our fork, which carries a few
    small fixes on top of upstream (listed in third_party/README.md)."""
    root: str = "LIDAR_Groundtruth/third_party/MS3D"
    python: str = "python"                        # interpreter for the `ms3d` conda env

    @property
    def tools(self) -> str:
        return str(Path(self.root) / "tools")

    def abspath(self, rel: str) -> str:
        """Resolve a path given relative to the MS3D root to an absolute path."""
        p = Path(rel)
        return str(p if p.is_absolute() else (Path(self.root) / rel).resolve())


@dataclass
class MCTrackCfg:
    """The vendored MCTrack install — the offline post-fusion tracker. Like MS3D
    it is called as a black box (its tracker core, via mctrack_runner.py in the
    `mctrack` conda env) and never edited. `config` is the tracking-only MCTrack
    YAML (see configs/zfull/zfull_mctrack.yaml)."""
    root: str = "LIDAR_Groundtruth/third_party/MCTrack"
    python: str = "python"                        # interpreter for the `mctrack` conda env
    config: str = "LIDAR_Groundtruth/configs/zfull/zfull_mctrack.yaml"
    conf_th: float = 0.8                          # two-tier write-back: cls +1 if track score >= this,
                                                  # -1 otherwise (MCTrack's own GLOBAL_TRACK_SCORE floor
                                                  # already dropped whole tracks below ~0.5)


@dataclass
class DatasetCfg:
    """Where the MS3D CustomDataset is materialized (outputs only, on /raid)."""
    workdir: str = "/raid/exi/ms3d_workdir/boreas_route_full"
    seq_name: str = "fullroute"


@dataclass
class HeadCfg:
    """One detector head in the ensemble. `cfg`/`ckpt` are relative to the MS3D
    root (or absolute). `name` must be unique — it namespaces the detection
    outputs (fixes the anchor/center eval_tag collision in the old scratch run)."""
    name: str
    cfg: str
    ckpt: str
    extra_tag: str = "default"


@dataclass
class DetectCfg:
    """Stage 2: the 36-view detection sweep (6 heads x sweeps x TTA)."""
    heads: List[HeadCfg] = field(default_factory=list)
    gpus: List[int] = field(default_factory=lambda: [1, 2, 3])
    sweeps: List[int] = field(default_factory=lambda: [1, 2, 4])
    tta: List[dict] = field(default_factory=lambda: [
        {"val": 0, "tag": "notta"}, {"val": 3, "tag": "rwf_rwr"}])
    batch_size: int = 2
    workers: int = 2


@dataclass
class RenderCfg:
    out: str = "render.mp4"
    fps: int = 10
    score_thr: float = 0.5
    bev_lim: float = 80.0
    panels: List[str] = field(default_factory=lambda: ["camera", "bev"])
    front_color: Optional[List[int]] = field(default_factory=lambda: [0, 255, 255])  # yellow (BGR)
    show_score: bool = True
    show_velocity: bool = False                  # BEV world-velocity arrows (needs MCTrack labels)
    color_by_id: bool = False                    # color each box by its track_id (needs MCTrack labels)
    ego_comp_camera: bool = False                # cancel ego motion over the lidar<->camera sync gap in the camera projection


@dataclass
class ExportCfg:
    """Stage 5 — the post-MCTrack export chain (see util/export.py): lidar-frame CSV
    -> ct_track smoothing -> per-frame txt labels -> lidar-frame video."""
    dir: str = "export"                          # holds the CSVs, the ct_track run dir and labels/
    ct_track_root: str = "LIDAR_Groundtruth/third_party/ct_track"
    python: str = "python"                       # interpreter with ct_track + pysteam (the `ms3d` env)
    merge_tracks: bool = True                    # ct_track: merge fragmented tracks after smoothing
    max_threads: int = 10                        # ct_track worker processes
    crop_range_m: float = 0.0                    # drop CT_TRACK boxes whose centre falls outside
                                                 # this +/- square in the data.rotate_deg frame —
                                                 # the detector's POINT_CLOUD_RANGE half-width, so
                                                 # the labels match what it can actually see.
                                                 # 0 disables. Applied to CT_TRACK only, never the
                                                 # intermediates (see export._crop_perimeter).
    video: Optional[str] = None                  # lidar-frame mp4; None -> skip rendering
    bev_dpi: int = 200
    id_fontsize: float = 5
    video_segments: int = 6                      # sample this many short segments instead of the
                                                 # whole route (half evenly spread, half busiest);
                                                 # 0 renders every frame
    video_segment_frames: int = 100              # frames per sampled segment


@dataclass
class TransferCfg:
    """Stage 6 — lidar->radar label transfer (see transfer.py): the ct_track CSV
    re-timed per radar azimuth into a radar-frame CSV + labels_radar/ txt folder,
    plus an optional lidar|radar side-by-side check video (radar_det transfer_video)."""
    dir: str = "transfer"                        # output dir (CSV + labels_radar/)
    csv: Optional[str] = None                    # input CT_TRACK csv; None -> the ct_track stage's output
    range_m: float = 75.2                        # radar BEV half-width; centroid crop bound
    n_queries: int = 5                           # subset_at_time samples per scan window (~62 ms apart)
    video: Optional[str] = None                  # side-by-side mp4 path; None -> skip rendering
    video_python: str = "python"                 # interpreter for the `radar` env (runs radar_det)
    video_segments: List[int] = field(default_factory=lambda: [2, 2, 2])
                                                 # windows: [evenly spread, densest traffic, fastest ego]
    video_segment_frames: int = 40               # radar frames per window (40 @ 4 Hz = 10 s)


@dataclass
class EvalCfg:
    classes: List[str] = field(default_factory=lambda: ["Car"])
    tracking: bool = True
    track_min_score: float = 0.5


@dataclass
class PipelineCfg:
    name: str
    data: DataCfg = field(default_factory=DataCfg)
    ms3d: MS3DCfg = field(default_factory=MS3DCfg)
    mctrack: MCTrackCfg = field(default_factory=MCTrackCfg)
    dataset: DatasetCfg = field(default_factory=DatasetCfg)
    detect: DetectCfg = field(default_factory=DetectCfg)
    # fusion is a passthrough dict (save_dir, shift_coor, kbf, ps_score_th,
    # tracking, temporal_refinement) -> written verbatim into the MS3D ps_config.
    fusion: dict = field(default_factory=dict)
    render: RenderCfg = field(default_factory=RenderCfg)
    export: ExportCfg = field(default_factory=ExportCfg)
    transfer: TransferCfg = field(default_factory=TransferCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    runs_dir: str = "runs"                        # scratch dir for generated MS3D configs

    @classmethod
    def _from_dict(cls, d: dict) -> "PipelineCfg":
        # optional fusion.experiment_name: substitutes {experiment_name} into any
        # string in the YAML (save_dir, render.out, ...). Popped so it doesn't leak
        # into the MS3D ps_config (the fusion block is written verbatim).
        exp = d.get("fusion", {}).pop("experiment_name", None)
        if exp:
            d = _expand(d, "{experiment_name}", str(exp))
        det = d.get("detect", {})
        return cls(
            name=d["name"],
            data=DataCfg(**d.get("data", {})),
            ms3d=MS3DCfg(**d.get("ms3d", {})),
            mctrack=MCTrackCfg(**d.get("mctrack", {})),
            dataset=DatasetCfg(**d.get("dataset", {})),
            detect=DetectCfg(heads=[HeadCfg(**h) for h in det.get("heads", [])],
                             **{k: v for k, v in det.items() if k != "heads"}),
            fusion=d.get("fusion", {}),
            render=RenderCfg(**d.get("render", {})),
            export=ExportCfg(**d.get("export", {})),
            transfer=TransferCfg(**d.get("transfer", {})),
            eval=EvalCfg(**d.get("eval", {})),
            runs_dir=d.get("runs_dir", "runs"),
        )

    @classmethod
    def all_from_yaml(cls, path: str, only: Optional[List[str]] = None) -> List["PipelineCfg"]:
        """One PipelineCfg per entry in the YAML's ``sequences:`` list (``<region>/<name>``),
        with {sequence}/{region} substituted throughout. Without that list the YAML
        describes a single run and one cfg is returned. ``only`` filters by sequence
        name (or by the full ``<region>/<name>``)."""
        d = yaml.safe_load(open(path))
        seqs = d.pop("sequences", None)
        if not seqs:
            return [cls._from_dict(d)]
        out = []
        for s in seqs:
            region, _, name = str(s).rpartition("/")
            if only and name not in only and str(s) not in only:
                continue
            dd = _expand(_expand(copy.deepcopy(d), "{sequence}", name), "{region}", region)
            out.append(cls._from_dict(dd))
        if only and not out:
            raise ValueError(f"no sequence in {path} matches {only}")
        return out

    @classmethod
    def from_yaml(cls, path: str, sequence: Optional[str] = None) -> "PipelineCfg":
        cfgs = cls.all_from_yaml(path, [sequence] if sequence else None)
        if len(cfgs) > 1:
            raise ValueError(f"{path} defines {len(cfgs)} sequences — pass --sequence to pick one")
        return cfgs[0]
