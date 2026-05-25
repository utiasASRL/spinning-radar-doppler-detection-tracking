"""lidar_gt CLI — run an experiment (eval or video) from a single config YAML.

    python -m lidar_gt.cli evaluate --config configs/experiments/<name>.yaml
    python -m lidar_gt.cli video    --config configs/experiments/<name>.yaml

Replaces the old per-experiment scripts: the YAML is the experiment.
"""
from __future__ import annotations
import argparse
import json
from .util.config import ExperimentCfg, DataCfg
from .data import BoreasData
from .detectors import Detector
from .tracking import SimpleTracker
from .labeler import SingleDetectorLabeler, MS3DEnsembleLabeler
from .eval import Evaluator
from .video import VideoBuilder


def _data(dc: DataCfg, require_gt=None, label_folder=None) -> BoreasData:
    return BoreasData(dc.root, dc.clip, dc.start_ts, dc.end_ts,
                      label_folder or dc.label_folder,
                      dc.require_gt if require_gt is None else require_gt)


def _frames(data: BoreasData, dc: DataCfg):
    fids = data.frame_ids()
    if dc.frame_range:
        fids = fids[dc.frame_range[0]:dc.frame_range[1]]
    return fids


def _labeler(lc, registry):
    tracker = SimpleTracker(**lc.tracker) if lc.tracker else None
    if lc.strategy == "single":
        return SingleDetectorLabeler(Detector.from_registry(lc.model, registry), tracker)
    if lc.strategy == "ms3d_ensemble":
        return MS3DEnsembleLabeler(lc.sources, lc.fusion, lc.fusion["data_config"],
                                   lc.fusion["ms3d_root"], registry=registry,
                                   tracker=tracker, refiner=lc.refiner, name=lc.fusion.get("name", "ens"))
    raise ValueError(f"unknown labeler strategy {lc.strategy!r}")


def cmd_evaluate(cfg, registry):
    data = _data(cfg.data, require_gt=True)
    fids = _frames(data, cfg.data)
    preds = _labeler(cfg.labeler, registry).label(data, fids)
    ev = Evaluator(classes=cfg.eval.classes)
    gt_det = {f: data.gt_boxes(f) for f in fids}
    out = {"model": cfg.name, "detection": ev.detection(gt_det, preds)}
    if cfg.eval.tracking:
        gtt = _data(cfg.data, require_gt=True, label_folder="labels_tracking")
        gt_trk = {f: gtt.gt_boxes(f) for f in fids if f in set(gtt.frame_ids())}
        out["tracking"] = ev.tracking(gt_trk, preds, min_score=cfg.eval.track_min_score)
    print(json.dumps(out, indent=2))
    return out


def cmd_video(cfg, registry):
    data = _data(cfg.data, require_gt=cfg.video.overlay_gt or cfg.data.require_gt)
    fids = _frames(data, cfg.data)
    labels = _labeler(cfg.labeler, registry).label(data, fids)
    gt = {f: data.gt_boxes(f) for f in fids} if cfg.video.overlay_gt else None
    vb = VideoBuilder(data, fps=cfg.video.fps, bev_lim=cfg.video.bev_lim,
                      score_thr=cfg.video.score_thr, panels=cfg.video.panels,
                      classes=cfg.video.classes)
    out = vb.build(labels, cfg.video.out, fids, gt=gt)
    print(f"wrote {out}")
    return out


def main():
    ap = argparse.ArgumentParser(prog="lidar_gt")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("evaluate", "video"):
        s = sub.add_parser(c)
        s.add_argument("--config", required=True)
        s.add_argument("--registry", default="configs/models.yaml")
    args = ap.parse_args()
    cfg = ExperimentCfg.from_yaml(args.config)
    {"evaluate": cmd_evaluate, "video": cmd_video}[args.cmd](cfg, args.registry)


if __name__ == "__main__":
    main()
