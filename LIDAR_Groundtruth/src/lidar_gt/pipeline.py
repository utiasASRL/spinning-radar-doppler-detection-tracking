"""The FT MS3D Ensemble pipeline — orchestrates the four stages end to end.

    build  ->  detect  ->  fuse  ->  render        (+ evaluate, on a labelled clip)

Each stage is a function below and a CLI subcommand (see cli.py). ``run`` chains
all of them; the individual stages let you re-tune fusion without re-running the
expensive detection sweep. Generated MS3D configs live in ``runs/<name>/``;
heavy artifacts (dataset, detections, final_ps_dict, video) live on /raid.
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List

from .boxes import Boxes
from .data import BoreasData
from .dataset import build_dataset, link_into_ms3d, write_dataset_config
from .detect import run_detection
from .detectors import load_ms3d_labels
from .eval import Evaluator
from .fusion import run_fusion, write_ps_config
from .util.config import PipelineCfg
from .util.transforms import rot_z
from .video import VideoBuilder


def _run_dir(cfg: PipelineCfg) -> Path:
    d = Path(cfg.runs_dir) / cfg.name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _frames(data: BoreasData, cfg: PipelineCfg) -> List[str]:
    fids = data.frame_ids()
    if cfg.data.frame_range:
        fids = fids[cfg.data.frame_range[0]:cfg.data.frame_range[1]]
    return fids


# ---- stages ----------------------------------------------------------------
def stage_build(cfg: PipelineCfg, force: bool = False) -> str:
    wd, seq = cfg.dataset.workdir, cfg.dataset.seq_name
    infos = Path(wd) / "sequences" / seq / f"{seq}.pkl"
    if not force and infos.exists():
        import pickle
        n = len(pickle.load(open(infos, "rb")))
        if n == len(_frames(BoreasData(cfg.data.root, cfg.data.sequence), cfg)):
            print(f"[build] {seq}: {n} frames already built -> skip", flush=True)
            link_into_ms3d(cfg)
            return wd
    return build_dataset(cfg)


def stage_detect(cfg: PipelineCfg, force: bool = False) -> str:
    link_into_ms3d(cfg)                                  # idempotent; dataset may be prebuilt
    rd = _run_dir(cfg)
    write_dataset_config(cfg, rd)
    return run_detection(cfg, str(rd / "ensemble_detections.txt"), force=force)


def stage_fuse(cfg: PipelineCfg, force: bool = False) -> str:
    final = Path(cfg.fusion["save_dir"]) / "final_ps_dict.pkl"
    if not force and final.exists():
        print(f"[fuse] {final} exists -> skip", flush=True)
        return str(final)
    rd = _run_dir(cfg)
    dets = rd / "ensemble_detections.txt"
    if not dets.exists():
        raise FileNotFoundError(f"{dets} missing — run `detect` first")
    data_cfg = write_dataset_config(cfg, rd)
    ps = write_ps_config(cfg, str(dets), data_cfg, rd)
    return run_fusion(cfg, ps)


def stage_mctrack(cfg: PipelineCfg, force: bool = False) -> dict:
    """Post-fusion: re-track final_ps_dict.pkl with MCTrack (offline) -> persistent
    track_ids + interpolation + world velocity, written as final_ps_dict_mctrack.pkl,
    then dumped to CSV (native + true-lidar-frame) — the CSV is the deliverable."""
    from .mctrack import run_offline_tracking
    dst = Path(cfg.fusion["save_dir"]) / "final_ps_dict_mctrack.pkl"
    if not force and dst.exists():
        print(f"[mctrack] {dst} exists -> skip", flush=True)
        return {"pkl": str(dst), **stage_csv(cfg)}
    pkl = run_offline_tracking(cfg)
    return {"pkl": pkl, **stage_csv(cfg)}


def stage_csv(cfg: PipelineCfg) -> dict:
    """MCTrack pkl -> native + true-lidar-frame CSVs (no ct_track, no video)."""
    from .util.export import run_csv
    return run_csv(cfg)


def stage_ms3d(cfg: PipelineCfg, force: bool = False) -> str:
    """Stages 1-3 for one sequence: materialize the dataset, run the detection
    sweep, fuse -> final_ps_dict.pkl. Each stage skips completed work, so a rerun
    after an interruption redoes only what is missing."""
    stage_build(cfg, force=force)
    stage_detect(cfg, force=force)
    return stage_fuse(cfg, force=force)


def stage_export(cfg: PipelineCfg) -> dict:
    """Stage 5 — lidar-frame CSV -> ct_track -> per-frame txt labels -> video."""
    from .util.export import run_export
    return run_export(cfg)


def stage_video_full(cfg: PipelineCfg, force: bool = False) -> dict:
    """Full-route lidar-frame video (``<export.video stem>_full.mp4``) from the
    existing CT_TRACK csv; renders every frame, does not re-run ct_track."""
    from .util.export import run_video_full
    return run_video_full(cfg, force=force)


def stage_transfer(cfg: PipelineCfg, force: bool = False) -> dict:
    """Stage 6 — ct_track lidar-frame labels -> per-radar-frame labels, re-timed
    per azimuth (see transfer.py): <sequence>_radar.csv + labels_radar/ + check video."""
    from .transfer import input_csv, render_video, run_transfer
    out = Path(cfg.transfer.dir) / f"{cfg.data.sequence}_radar.csv"
    if not force and out.exists():
        print(f"[transfer] {out} exists -> skip", flush=True)
        video = cfg.transfer.video
        if video and not Path(video).exists():       # labels done, video missing
            video = render_video(cfg, str(out), str(input_csv(cfg)))
        return {"csv": str(out), "labels": str(Path(cfg.transfer.dir) / "labels_radar"),
                "video": video}
    return run_transfer(cfg)


def stage_render(cfg: PipelineCfg, fname: str = "final_ps_dict.pkl", out: str = None) -> str:
    data = BoreasData(cfg.data.root, cfg.data.sequence, deskew=cfg.data.deskew)
    fids = _frames(data, cfg)
    labels = load_labels(cfg, fname)
    fc = tuple(cfg.render.front_color) if cfg.render.front_color else None
    vb = VideoBuilder(data, fps=cfg.render.fps, score_thr=cfg.render.score_thr,
                      bev_lim=cfg.render.bev_lim, panels=cfg.render.panels,
                      front_color=fc, show_score=cfg.render.show_score,
                      rotate_deg=cfg.data.rotate_deg, show_velocity=cfg.render.show_velocity,
                      color_by_id=cfg.render.color_by_id,
                      ego_comp_camera=cfg.render.ego_comp_camera,
                      hide_ids=getattr(cfg.render, "hide_ids", False))
    out = vb.build(labels, out or cfg.render.out, fids)
    print(f"[render] wrote {out}", flush=True)
    return out


def run(cfg: PipelineCfg, build: bool = True) -> str:
    """Full pipeline. `build=False` reuses an already-materialized dataset."""
    if build:
        stage_build(cfg)
    stage_detect(cfg)
    stage_fuse(cfg)
    return stage_render(cfg)


# ---- consumers of the fused labels -----------------------------------------
def load_labels(cfg: PipelineCfg, fname: str = "final_ps_dict.pkl") -> Dict[str, Boxes]:
    """Load the fused FT MS3D Ensemble labels as {frame_id: Boxes}, in the lidar
    frame. final_ps is stored in the vehicle-aligned (rotated) frame for downstream
    radar; we undo the +deg rotation here so render/eval line up with the camera
    calib and the lidar-frame GT. `fname` selects which labels file under
    fusion.save_dir to load (e.g. the MCTrack-retracked final_ps_dict_mctrack.pkl)."""
    final = Path(cfg.fusion["save_dir"]) / fname
    labels = load_ms3d_labels(str(final), shift_z=cfg.fusion.get("shift_coor", 2.05))
    if cfg.data.rotate_deg:
        T = rot_z(-cfg.data.rotate_deg)
        labels = {f: b.transform(T) for f, b in labels.items()}
    return labels


def evaluate(cfg: PipelineCfg) -> dict:
    """Score the fused labels against GT (labelled clip only, e.g. boreas-objects-v1).
    Use this to tune the fusion/tracking parameters in the YAML."""
    data = BoreasData(cfg.data.root, cfg.data.sequence, require_gt=True)
    fids = _frames(data, cfg)
    preds = load_labels(cfg)
    preds = {f: preds.get(f, Boxes.empty()) for f in fids}
    ev = Evaluator(classes=cfg.eval.classes)
    gt = {f: data.gt_boxes(f) for f in fids}
    out = {"model": cfg.name, "detection": ev.detection(gt, preds)}
    if cfg.eval.tracking:
        gtt = BoreasData(cfg.data.root, cfg.data.sequence, require_gt=True,
                         label_folder="labels_tracking")
        gt_trk = {f: gtt.gt_boxes(f) for f in fids if f in set(gtt.frame_ids())}
        out["tracking"] = ev.tracking(gt_trk, preds, min_score=cfg.eval.track_min_score)
    return out
