"""radar_det CLI — train / eval / viz a radar BEV detector from one YAML config.

All run logic lives here (not in scratch scripts); outputs (checkpoints, renders)
go to the config's out_dir on /raid.

    python -m radar_det.cli train --config configs/resnet50_centernet.yaml
    python -m radar_det.cli eval  --config <cfg> --ckpt <path>
    python -m radar_det.cli viz   --config <cfg> --ckpt <path> --n 8 --out <dir>
    python -m radar_det.cli video --config <cfg> --mode gt    --frames 0 300 --out out.mp4
    python -m radar_det.cli video --config <cfg> --mode infer --ckpt <path>  --out out.mp4
"""
from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import torch

from .util.config import load_config
from .data.bev import BevGrid
from .data.radar import RadarClip
from .data.labels import RadarLabeler
from .data.dataset import RadarDetDataset, temporal_split
from .data.augment import AugmentedDataset, build_augment
from .models.build import build_detector
from .train.trainer import Trainer
from .eval.evaluator import Evaluator
from .viz.bev import render_overlay
from .viz.video import TwoPanelVideo
from lidar_gt.data import BoreasData


_DOPPLER_CHANNELS = {None: 1, "vel": 2, "val": 2, "vel_val": 3}


def _doppler_mode(cfg):
    """Doppler channel layout: None (power only), 'vel_val' (power+velocity+validity),
    'vel' (power+velocity), or 'val' (power+validity). data.doppler_channels selects;
    default 'vel_val'."""
    if not getattr(cfg.data, "doppler_vel", False):
        return None
    return getattr(cfg.data, "doppler_channels", "vel_val")


def _in_channels(cfg):
    return _DOPPLER_CHANNELS[_doppler_mode(cfg)]


def _doppler_csv(cfg, seq_cfg):
    """Per-seq doppler CSV path (explicit override, else standard Boreas layout), or None."""
    if not getattr(cfg.data, "doppler_vel", False):
        return None
    return getattr(seq_cfg, "doppler_csv", None) or \
        str(Path(cfg.data.root) / seq_cfg.seq / "media" / "doppler_velocities.csv")


def build_data(cfg):
    grid = BevGrid(range_m=cfg.data.bev.range_m, size=cfg.data.bev.size)
    clips = []
    for seq_cfg in cfg.data.sequences:
        clip = RadarClip(cfg.data.root, seq_cfg.seq, grid,
                         doppler_csv=_doppler_csv(cfg, seq_cfg), doppler_mode=_doppler_mode(cfg),
                         doppler_ego_remove=getattr(cfg.data, "doppler_ego_remove", False))
        clips.append((clip, RadarLabeler(seq_cfg.ps_dict, clip, max_dt_us=getattr(cfg.data, "max_dt_us", 60000),
                                         rotate_deg=getattr(seq_cfg, "rotate_deg", 0.0))))
    return grid, RadarDetDataset(clips)


def _report(model, splits, cfg):
    for name, split in splits:
        results = Evaluator(model, split, score_thr=cfg.eval.score_thr).evaluate(tuple(cfg.eval.iou_thrs))
        print(f"  {name:4s}  " + "  ".join(
            f"AP@{iou_thr}={metrics['AP']:.3f}" for iou_thr, metrics in results.items()))


def cmd_train(cfg):
    seed = getattr(cfg.train, "seed", 42)
    grid, dataset = build_data(cfg)
    train_set, val_set, test_set = temporal_split(dataset, tuple(cfg.data.split))
    print(f"dataset: {len(dataset)} frames -> "
          f"train {len(train_set)} / val {len(val_set)} / test {len(test_set)}")
    aug = build_augment(cfg, grid, seed)
    if aug is not None:
        train_set = AugmentedDataset(train_set, aug)
        print(f"augment (train only): rotation +/-{aug.rotation_deg:g} deg, "
              f"hflip {aug.p_hflip:g}, vflip {aug.p_vflip:g}")
    model = build_detector(cfg.model, grid, _in_channels(cfg), seed=seed)

    def val_ap(trained_model):  # per-epoch validation AP (same IoU thresholds as final report)
        results = Evaluator(trained_model, val_set, score_thr=cfg.eval.score_thr).evaluate(tuple(cfg.eval.iou_thrs))
        return {f"AP@{iou_thr}": metrics["AP"] for iou_thr, metrics in results.items()}

    Trainer(model, train_set, val_set, lr=cfg.train.lr, epochs=cfg.train.epochs,
            batch_size=cfg.train.batch_size, num_workers=cfg.train.num_workers,
            amp=cfg.train.amp, ckpt_dir=cfg.train.out_dir, seed=seed, val_metrics_fn=val_ap,
            grad_clip=getattr(cfg.train, "grad_clip", None)).train()
    print("final metrics:")  # loss_curve.png is rewritten live each epoch by the trainer
    _report(model, [("val", val_set), ("test", test_set)], cfg)
    _write_video(cfg, dataset, grid, _infer_fids(cfg, dataset),  # pipeline default: test-split infer video
                 str(Path(cfg.train.out_dir) / "infer_test.mp4"), "infer", model)


def cmd_eval(cfg, ckpt):
    grid, dataset = build_data(cfg)
    _, val_set, test_set = temporal_split(dataset, tuple(cfg.data.split))
    model = build_detector(cfg.model, grid, _in_channels(cfg))
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
    _report(model, [("val", val_set), ("test", test_set)], cfg)


def cmd_viz(cfg, ckpt, count, out_dir):
    grid, dataset = build_data(cfg)
    _, _, test_set = temporal_split(dataset, tuple(cfg.data.split))
    model = build_detector(cfg.model, grid, _in_channels(cfg))
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
    model.eval()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    step = max(1, len(test_set) // count)
    for i in range(0, len(test_set), step):
        sample = test_set[i]
        pred = model.predict(sample["image"][None], score_thr=0.3)[0]
        overlay = render_overlay(sample["image"][0].numpy(), grid, sample["boxes"], sample["ignore"], pred)
        cv2.imwrite(str(Path(out_dir) / f"{sample['frame_id']}.png"), overlay)
    print(f"wrote ~{count} overlays to {out_dir}")


def _infer_fids(cfg, dataset, frames=None):
    """Test-split frame ids of the first clip (optionally windowed by [start, end))."""
    _, _, test_set = temporal_split(dataset, tuple(cfg.data.split))
    fids = [dataset.samples[i][1] for i in test_set.indices if dataset.samples[i][0] == 0]
    return fids[frames[0]:frames[1]] if frames else fids


def _write_video(cfg, dataset, grid, fids, out, mode, model=None):
    clip, labeler = dataset.clips[0]                       # single-sequence configs
    lidar = BoreasData(cfg.data.root, cfg.data.sequences[0].seq)
    vcfg = getattr(cfg, "video", None)
    if model is not None:
        model.eval()
    print(f"video ({mode}): {len(fids)} frames -> {out}")
    TwoPanelVideo(clip, labeler, grid, lidar, fps=getattr(vcfg, "fps", 10),
                  score_thr=getattr(vcfg, "score_thr", 0.3), model=model).build(fids, out)
    print(f"wrote {out}")


def cmd_video(cfg, mode, ckpt, frames, out):
    grid, dataset = build_data(cfg)
    if mode == "infer":
        model = build_detector(cfg.model, grid, _in_channels(cfg))
        model.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
        _write_video(cfg, dataset, grid, _infer_fids(cfg, dataset, frames), out, mode, model)
    else:  # gt: any window of the config sequence that has GT
        clip, labeler = dataset.clips[0]
        all_fids = clip.frame_ids()
        lo, hi = frames if frames else (0, len(all_fids))
        fids = [f for f in all_fids[lo:hi] if labeler.has_gt_for(f)]
        _write_video(cfg, dataset, grid, fids, out, mode)


def main():
    parser = argparse.ArgumentParser(prog="radar_det")
    subparsers = parser.add_subparsers(dest="cmd", required=True)
    for cmd_name in ("train", "eval", "viz", "video"):
        cmd_parser = subparsers.add_parser(cmd_name)
        cmd_parser.add_argument("--config", required=True)
        if cmd_name in ("eval", "viz"):
            cmd_parser.add_argument("--ckpt", required=True)
        if cmd_name == "viz":
            cmd_parser.add_argument("--n", type=int, default=8)
            cmd_parser.add_argument("--out", default="_debug/viz")
        if cmd_name == "video":
            cmd_parser.add_argument("--mode", choices=["gt", "infer"], required=True)
            cmd_parser.add_argument("--ckpt")                 # required for --mode infer
            cmd_parser.add_argument("--frames", type=int, nargs=2, metavar=("START", "END"))
            cmd_parser.add_argument("--out", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.cmd == "train":
        cmd_train(cfg)
    elif args.cmd == "eval":
        cmd_eval(cfg, args.ckpt)
    elif args.cmd == "viz":
        cmd_viz(cfg, args.ckpt, args.n, args.out)
    else:
        if args.mode == "infer" and not args.ckpt:
            parser.error("--ckpt is required for --mode infer")
        cmd_video(cfg, args.mode, args.ckpt, args.frames, args.out)


if __name__ == "__main__":
    main()
