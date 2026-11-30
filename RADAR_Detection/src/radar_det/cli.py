"""radar_det CLI — train / eval / viz a radar BEV detector from one YAML config.

All run logic lives here (not in scratch scripts); outputs (checkpoints, renders)
go to the config's out_dir.

    python -m radar_det.cli train --config configs/rafd_zfull_b4_pre_nowd.yaml
    python -m radar_det.cli eval  --config <cfg> --ckpt <path> [--dump-csv <prefix>]
    python -m radar_det.cli viz   --config <cfg> --ckpt <path> --n 8 --out <dir>
    python -m radar_det.cli video --config <cfg> --mode gt    --frames 0 300 --out out.mp4
    python -m radar_det.cli video --config <cfg> --mode infer --ckpt <path>  --out out.mp4
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import cv2
import torch

from .util.config import load_config
from .data.bev import BevGrid
from .data.radar import RadarClip, PngRadarClip
from .data.labels import RadarLabeler, CsvRadarLabeler
from .data.dataset import RadarDetDataset, temporal_split, route_split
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


def _velocity_csv(cfg, seq_cfg):
    """GT ego-velocity sidecar for pose-free remove_doppler (explicit override, else the
    staged layout {root}/velocity/{seq}.csv). None when the flag is off or the velocity
    comes from the scan's own doppler fit (remove_doppler_velocity: doppler)."""
    if not getattr(cfg.data, "remove_doppler", False):
        return None
    if getattr(cfg.data, "remove_doppler_velocity", "gt") != "gt":
        return None
    return getattr(seq_cfg, "velocity_csv", None) or \
        str(Path(cfg.data.root) / "velocity" / f"{seq_cfg.seq}.csv")


def build_data(cfg):
    grid = BevGrid(range_m=cfg.data.bev.range_m, size=cfg.data.bev.size)
    clips = []
    for seq_cfg in cfg.data.sequences:
        if getattr(seq_cfg, "radar_csv", None):  # pre-projected radar-frame labels: no poses needed
            # data.full_clip: use the pose-ful RadarClip anyway (video rendering needs radar
            # poses + lidar sync; only works where applanix/calib are on disk, i.e. locally)
            clip_cls = RadarClip if getattr(cfg.data, "full_clip", False) else PngRadarClip
            kwargs = {} if clip_cls is RadarClip else {"velocity_csv": _velocity_csv(cfg, seq_cfg)}
            clip = clip_cls(cfg.data.root, seq_cfg.seq, grid,
                            remove_offset=getattr(cfg.data, "remove_offset", True),
                            remove_doppler=getattr(cfg.data, "remove_doppler", False),
                            remove_doppler_velocity=getattr(cfg.data, "remove_doppler_velocity", "gt"),
                            doppler_csv=_doppler_csv(cfg, seq_cfg), doppler_mode=_doppler_mode(cfg),
                            doppler_neighbors=getattr(cfg.data, "doppler_neighbors", 0), **kwargs)
            clips.append((clip, CsvRadarLabeler(seq_cfg.radar_csv)))
            continue
        clip = RadarClip(cfg.data.root, seq_cfg.seq, grid,
                         doppler_csv=_doppler_csv(cfg, seq_cfg), doppler_mode=_doppler_mode(cfg),
                         doppler_ego_remove=getattr(cfg.data, "doppler_ego_remove", False),
                         remove_offset=getattr(cfg.data, "remove_offset", True),
                         remove_doppler=getattr(cfg.data, "remove_doppler", False),
                         remove_doppler_velocity=getattr(cfg.data, "remove_doppler_velocity", "gt"),
                         doppler_neighbors=getattr(cfg.data, "doppler_neighbors", 0))
        clips.append((clip, RadarLabeler(seq_cfg.ps_dict, clip, max_dt_us=getattr(cfg.data, "max_dt_us", 60000),
                                         rotate_deg=getattr(seq_cfg, "rotate_deg", 0.0))))
    # multi-frame models (RaFD) need a stack of frames + track-derived flow supervision; the
    # frame count is a property of the model, so it is read from cfg.model (default 1 = legacy).
    n_frames = int(getattr(cfg.model, "n_frames", 1))
    tau = int(getattr(cfg.model, "tau", 1))
    per_frame = bool(getattr(cfg.model, "per_frame_boxes", cfg.model.name == "sira"))
    return grid, RadarDetDataset(clips, n_frames=n_frames, tau=tau, per_frame_boxes=per_frame)


def _split(cfg, dataset):
    """train/val/test Subsets: whole-route split when data.split_routes gives val/test
    sequence lists, else the contiguous temporal split over all samples."""
    routes = getattr(cfg.data, "split_routes", None)
    if routes is not None:
        clip_seqs = [seq_cfg.seq for seq_cfg in cfg.data.sequences]
        return route_split(dataset, clip_seqs, routes.val, routes.test)
    return temporal_split(dataset, tuple(cfg.data.split))


def _init_wandb(cfg):
    """W&B run when train.wandb_project is set, else None. Never load-bearing: any init
    failure (no login, no internet — compute nodes only reach wandb via the cluster's
    httpproxy module) degrades to offline mode, then to no logging, with a warning."""
    import json
    project = getattr(cfg.train, "wandb_project", None)
    if not project:
        return None
    cfg_dict = json.loads(json.dumps(cfg, default=lambda o: vars(o)))
    try:
        import wandb
    except ImportError as err:
        print(f"wandb logging disabled ({err})")
        return None
    run_dir = Path(cfg.train.out_dir)
    run_dir.mkdir(parents=True, exist_ok=True)   # per-run wandb dir: no cross-run local collisions
    attempts = [
        {"id": cfg.name, "resume": "allow"},     # one continuous run across restarts...
        {},                                      # ...unless a zombie holds the id: fresh auto-id run
        {"mode": "offline"},                     # ...or no network at all: log locally, sync later
    ]
    for extra in attempts:
        try:
            return wandb.init(project=project, name=cfg.name, config=cfg_dict, dir=str(run_dir),
                              settings=wandb.Settings(init_timeout=60), **extra)
        except Exception as err:
            print(f"wandb init failed ({extra or 'default'}): {err}")
    print("wandb logging disabled")
    return None


def _subsample(split, cap):
    """Evenly strided Subset of at most `cap` samples (identity when small enough)."""
    if not cap or len(split) <= cap:
        return split
    stride = -(-len(split) // cap)  # ceil
    return torch.utils.data.Subset(split, list(range(0, len(split), stride)))


def _report(model, splits, cfg, dump_prefix=None, seq_names=None):
    workers = int(getattr(cfg.train, "num_workers", 0)) if hasattr(cfg, "train") else 0
    spawn = bool(getattr(cfg.train, "loader_spawn", False)) if hasattr(cfg, "train") else False
    for name, split in splits:
        # dump_prefix: the same forward pass also writes every box to
        # <prefix>_<split>.csv, so tracking gets its input without a second pass.
        results = Evaluator(model, split, score_thr=cfg.eval.score_thr, num_workers=workers,
                            loader_spawn=spawn, seq_names=seq_names).evaluate(
            tuple(cfg.eval.iou_thrs),
            dump_csv=f"{dump_prefix}_{name}.csv" if dump_prefix else None)
        print(f"  {name:4s}  " + "  ".join(
            # 5 decimals: the paper table quotes AP*100 to 2 dp, so 3 decimals here
            # (0.1 on that scale) would lose the digits it needs.
            f"AP@{iou_thr}={metrics['AP']:.5f}" for iou_thr, metrics in results.items()))


def cmd_train(cfg, resume=False):
    rank = int(os.environ.get("RANK", "0"))    # torchrun rank; 0 in single-GPU runs
    seed = getattr(cfg.train, "seed", 42)
    grid, dataset = build_data(cfg)
    train_set, val_set, test_set = _split(cfg, dataset)
    if rank == 0:
        print(f"dataset: {len(dataset)} frames -> "
              f"train {len(train_set)} / val {len(val_set)} / test {len(test_set)}")
    aug = build_augment(cfg, grid, seed)
    if aug is not None:
        train_set = AugmentedDataset(train_set, aug)
        if rank == 0:
            print(f"augment (train only): rotation +/-{aug.rotation_deg:g} deg, "
                  f"hflip {aug.p_hflip:g}, vflip {aug.p_vflip:g}")
    model = build_detector(cfg.model, grid, _in_channels(cfg), seed=seed)

    # per-epoch val loss/AP can dominate wall time on multi-route datasets; cap it (final
    # _report below always uses the full splits)
    epoch_val = _subsample(val_set, getattr(cfg.eval, "per_epoch_val_frames", None))
    if len(epoch_val) < len(val_set) and rank == 0:
        print(f"per-epoch val: {len(epoch_val)} of {len(val_set)} frames (evenly strided)")

    def val_ap(trained_model):  # per-epoch validation AP (same IoU thresholds as final report)
        results = Evaluator(trained_model, epoch_val, score_thr=cfg.eval.score_thr).evaluate(tuple(cfg.eval.iou_thrs))
        return {f"ap/{iou_thr}": metrics["AP"] for iou_thr, metrics in results.items()}

    resume_from = Path(cfg.train.out_dir) / "last.pt" if resume else None
    if resume_from is not None and not resume_from.exists():
        if rank == 0:
            print(f"resume: no {resume_from}, starting fresh")
        resume_from = None
    wandb_run = _init_wandb(cfg) if rank == 0 else None
    Trainer(model, train_set, epoch_val, lr=cfg.train.lr, epochs=cfg.train.epochs,
            batch_size=cfg.train.batch_size, num_workers=cfg.train.num_workers,
            weight_decay=getattr(cfg.train, "weight_decay", 0.0),
            amp=cfg.train.amp, ckpt_dir=cfg.train.out_dir, seed=seed, val_metrics_fn=val_ap,
            grad_clip=getattr(cfg.train, "grad_clip", None),
            loader_spawn=getattr(cfg.train, "loader_spawn", False),
            stop_after=getattr(cfg.train, "stop_after", None),
            log_fn=wandb_run.log if wandb_run else None).train(resume_from=resume_from)
    if wandb_run:
        wandb_run.finish()
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()           # per-rank cleanup; no collectives after train()
    if rank != 0:                              # rank 0 alone runs the full-split report/video
        return
    print("final metrics:")  # loss_curve.png is rewritten live each epoch by the trainer
    _report(model, [("val", val_set), ("test", test_set)], cfg)
    if getattr(cfg.train, "final_video", True):  # skip where lidar data is absent (cluster)
        _write_video(cfg, dataset, grid, _infer_fids(cfg, dataset),  # pipeline default: test-split infer video
                     str(Path(cfg.train.out_dir) / "infer_test.mp4"), "infer", model)


def cmd_eval(cfg, ckpt, dump_csv=None):
    grid, dataset = build_data(cfg)
    _, val_set, test_set = _split(cfg, dataset)
    model = build_detector(cfg.model, grid, _in_channels(cfg))
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
    _report(model, [("val", val_set), ("test", test_set)], cfg,
            dump_prefix=dump_csv, seq_names=[s.seq for s in cfg.data.sequences])


def cmd_viz(cfg, ckpt, count, out_dir):
    grid, dataset = build_data(cfg)
    _, _, test_set = _split(cfg, dataset)
    model = build_detector(cfg.model, grid, _in_channels(cfg))
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
    model.eval()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    step = max(1, len(test_set) // count)
    for i in range(0, len(test_set), step):
        sample = test_set[i]
        pred = model.predict(sample["image"][None], score_thr=0.3)[0]
        overlay = render_overlay(sample["image"][0].numpy(), grid, sample["boxes"], sample["ignore"], pred,
                                 normalize=False)  # radar power: faithful [0,1]->[0,255], no percentile stretch
        cv2.imwrite(str(Path(out_dir) / f"{sample['frame_id']}.png"), overlay)
    print(f"wrote ~{count} overlays to {out_dir}")


def _infer_fids(cfg, dataset, frames=None):
    """Test-split frame ids of the first clip (optionally windowed by [start, end))."""
    _, _, test_set = _split(cfg, dataset)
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
    dc = subparsers.add_parser("doppler_csv",
                               help="radar PNG dir -> per-azimuth doppler_velocities.csv "
                                    "(Python port of spinning-radar-doppler)")
    dc.add_argument("--radar-dir", required=True, help="directory of Boreas-RT radar PNGs")
    dc.add_argument("--out", required=True, help="output CSV path")
    dc.add_argument("--no-ransac", action="store_true",
                    help="write all measured pairs instead of RANSAC ego-model inliers")
    tv = subparsers.add_parser("transfer_video",
                               help="transfer radar csv -> lidar|radar side-by-side mp4")
    tv.add_argument("--root", required=True, help="Boreas root containing the sequence")
    tv.add_argument("--seq", required=True)
    tv.add_argument("--csv", required=True, help="transfer stage radar-frame CSV")
    tv.add_argument("--src-csv", required=True, help="CT_TRACK lidar-frame CSV it consumed")
    tv.add_argument("--out", required=True, help="output mp4 path")
    tv.add_argument("--range-m", type=float, default=75.2)
    tv.add_argument("--size", type=int, default=1024)
    tv.add_argument("--fps", type=int, default=4)
    tv.add_argument("--segments", type=int, nargs=3, default=[2, 2, 2],
                    metavar=("EVEN", "DENSE", "FAST"))
    tv.add_argument("--segment-frames", type=int, default=40)
    tv.add_argument("--dpi", type=int, default=150)
    tv.add_argument("--full", action="store_true",
                    help="render the whole route (empty frames too); ignores --segments")
    for cmd_name in ("train", "eval", "viz", "video"):
        cmd_parser = subparsers.add_parser(cmd_name)
        cmd_parser.add_argument("--config", required=True)
        if cmd_name == "train":
            cmd_parser.add_argument("--resume", action="store_true",
                                    help="continue from out_dir/last.pt if it exists")
        if cmd_name in ("eval", "viz"):
            cmd_parser.add_argument("--ckpt", required=True)
        if cmd_name == "eval":
            cmd_parser.add_argument("--dump-csv", metavar="PREFIX",
                                    help="also write every prediction to <PREFIX>_<split>.csv "
                                         "in the same forward pass (tracking's input)")
        if cmd_name == "viz":
            cmd_parser.add_argument("--n", type=int, default=8)
            cmd_parser.add_argument("--out", default="_debug/viz")
        if cmd_name == "video":
            cmd_parser.add_argument("--mode", choices=["gt", "infer"], required=True)
            cmd_parser.add_argument("--ckpt")                 # required for --mode infer
            cmd_parser.add_argument("--frames", type=int, nargs=2, metavar=("START", "END"))
            cmd_parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.cmd == "doppler_csv":
        from .util.doppler_extract import write_doppler_csv
        rows = write_doppler_csv(args.radar_dir, args.out, use_ransac=not args.no_ransac)
        print(f"wrote {rows} rows to {args.out}")
        return
    if args.cmd == "transfer_video":
        from .viz.transfer_video import run_transfer_video
        run_transfer_video(args.root, args.seq, args.csv, args.src_csv, args.out,
                           range_m=args.range_m, size=args.size, fps=args.fps,
                           n_even=args.segments[0], n_dense=args.segments[1],
                           n_fast=args.segments[2], seg_len=args.segment_frames,
                           dpi=args.dpi, full=args.full)
        return
    cfg = load_config(args.config)
    if args.cmd == "train":
        cmd_train(cfg, resume=args.resume)
    elif args.cmd == "eval":
        cmd_eval(cfg, args.ckpt, args.dump_csv)
    elif args.cmd == "viz":
        cmd_viz(cfg, args.ckpt, args.n, args.out)
    else:
        if args.mode == "infer" and not args.ckpt:
            parser.error("--ckpt is required for --mode infer")
        cmd_video(cfg, args.mode, args.ckpt, args.frames, args.out)


if __name__ == "__main__":
    main()
