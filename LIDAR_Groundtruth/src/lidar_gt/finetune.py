"""Reproduce the two Waymo->Boreas fine-tuned heads (gtft_v3_rot45) used by FT MS3D Ensemble.

These heads (PV-RCNN++ anchor + center, epoch 10) are the two detectors fused
in the labelling pipeline. They are a fixed input there; this module exists so
their provenance lives in the repo, not in a scratch script. Two steps:

  build_finetune_dataset  GT-annotated MS3D CustomDataset from boreas-objects-v1
                          labels (Car & Misc -> Vehicle; standard CCW heading
                          = -phi; zero-point boxes dropped). Reuses the unlabelled
                          base build's raw sweeps/poses by symlink.
  train_head              distributed MS3D train.py with the snapshotted FT config
                          (configs/finetune/*.yaml) + Waymo pretrained init.

CLI:
  python -m lidar_gt.finetune build --base <dir> --labels <dir> --out <dir>
  python -m lidar_gt.finetune train --head anchorhead   # or centerhead

The exact recipe is in the README ("Fine-tuned heads").
"""
from __future__ import annotations
import argparse
import os
import pickle
import subprocess
from pathlib import Path
import numpy as np

from .util.config import MS3DCfg
from .util.transforms import rot_z

NAME_MAP = {"Car": "Vehicle", "Misc": "Vehicle",          # merged large + small vehicles
            "Pedestrian": "Pedestrian", "Cyclist": "Cyclist"}


def _annos(frame_id: str, labels_dir: str, rotate_deg: float = 0.0):
    names, boxes, dropped = [], [], 0
    for line in open(f"{labels_dir}/{frame_id}.txt"):
        p = line.split()
        if p[9] == "None" or int(p[9]) == 0:              # unlearnable: no points in box
            dropped += 1
            continue
        l, w, h = float(p[2]), float(p[3]), float(p[4])
        x, y, z = float(p[5]), float(p[6]), float(p[7])
        names.append(NAME_MAP[p[1]])
        boxes.append([x, y, z, l, w, h, -float(p[8])])    # standard CCW heading = -stored phi
    gb = np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 7), np.float32)
    if rotate_deg and len(gb):                            # match the +deg vehicle-align of the sweeps
        R = rot_z(rotate_deg)[:2, :2].astype(np.float32)
        gb[:, :2] = gb[:, :2] @ R.T                       # rotate centres +deg
        gb[:, 6] += np.deg2rad(rotate_deg)                # rotate heading +deg
    return {"name": np.array(names), "gt_boxes_lidar": gb}, dropped


def build_finetune_dataset(base_build: str, labels_dir: str, out_dir: str,
                           rotate_deg: float = 0.0) -> str:
    """Write the GT-annotated FT dataset. `base_build` is an unlabelled MS3D build
    of the same clips (provides lidar/<fid>.npy + lidar_odom.npy). With
    `rotate_deg`, the sweeps are rotated +deg CCW about z, every pose is conjugated
    by the same rotation, and the GT boxes are rotated to match — i.e. the model is
    fine-tuned in the SAME vehicle-aligned frame the rotated inference pipeline uses
    (so the test orientation is centred in the training distribution, not at its
    ±deg aug edge). Without it, sweeps/poses are symlinked verbatim (original)."""
    R4 = rot_z(rotate_deg).astype(np.float32) if rotate_deg else None
    os.makedirs(f"{out_dir}/ImageSets", exist_ok=True)
    for s in ("train", "val", "test"):
        Path(f"{out_dir}/ImageSets/{s}.txt").write_text(Path(f"{base_build}/ImageSets/{s}.txt").read_text())
    n_frames = n_boxes = n_dropped = 0
    for clip in sorted(os.listdir(f"{base_build}/sequences")):
        d = Path(out_dir) / "sequences" / clip
        d.mkdir(parents=True, exist_ok=True)
        if R4 is None:
            for link in ("lidar", "lidar_odom.npy"):
                dst = d / link
                if not dst.is_symlink():
                    os.symlink(f"{base_build}/sequences/{clip}/{link}", dst)
        else:                                            # rotated copy of sweeps + poses
            (d / "lidar").mkdir(exist_ok=True)
            odom = np.load(f"{base_build}/sequences/{clip}/lidar_odom.npy").astype(np.float32)
            np.save(d / "lidar_odom.npy", np.einsum("ij,njk,kl->nil", R4, odom, R4.T))
        infos = pickle.load(open(f"{base_build}/sequences/{clip}/{clip}.pkl", "rb"))
        for info in infos:
            if R4 is None:
                info["lidar_path"] = info["lidar_path"].replace(base_build, out_dir)
            else:
                pts = np.load(info["lidar_path"]).astype(np.float32)
                pts[:, :2] = pts[:, :2] @ R4[:2, :2].T
                info["lidar_path"] = str(d / "lidar" / Path(info["lidar_path"]).name)
                np.save(info["lidar_path"], pts)
                info["pose"] = R4 @ np.asarray(info["pose"], np.float32) @ R4.T
            info["annos"], drop = _annos(info["frame_id"], labels_dir, rotate_deg)
            n_frames += 1
            n_boxes += len(info["annos"]["name"])
            n_dropped += drop
        pickle.dump(infos, open(d / f"{clip}.pkl", "wb"))
        print(f"[ft-build] {clip}: {len(infos)} frames", flush=True)
    print(f"[ft-build] TOTAL {n_frames} frames, {n_boxes} boxes, {n_dropped} zero-point dropped -> {out_dir}",
          flush=True)
    return out_dir


def train_head(ms3d: MS3DCfg, head: str, gpus=(1, 2, 3), num_epochs: int = 10,
               master_port: int = 29505, cfg_name: str = None,
               extra_tag: str = "gtft_v3_rot45") -> None:
    """Fine-tune one head (anchorhead|centerhead) from the Waymo pretrained ckpt.
    Snapshotted config: configs/finetune/boreas_gtft_v3_rot45_pv_rcnn_plusplus_<head>_4f.yaml
    (place it under MS3D tools/cfgs/target_custom/ — see the README). The defaults
    reproduce the checkpoints the pipeline loads; for a different run pass its head
    cfg via ``cfg_name`` and a distinct ``extra_tag`` so it does not overwrite them."""
    cfg = cfg_name or f"cfgs/target_custom/boreas_gtft_v3_rot45_pv_rcnn_plusplus_{head}_4f.yaml"
    pre = ms3d.abspath(f"model_zoo/waymo_pretrained/waymo_pv_rcnn_plusplus_resnet_{head}_4f_xyzt_allcls.pth")
    cmd = [ms3d.python, "-m", "torch.distributed.launch",
           f"--nproc_per_node={len(gpus)}", f"--master_port={master_port}", "train.py",
           "--launcher", "pytorch", "--cfg_file", cfg, "--pretrained_model", pre,
           "--extra_tag", extra_tag, "--val_loss",
           "--num_epochs_to_eval", str(num_epochs), "--wo_gpu_stat"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)))
    if subprocess.run(cmd, cwd=ms3d.tools, env=env).returncode != 0:
        raise RuntimeError(f"fine-tuning {head} failed")


def main():
    ap = argparse.ArgumentParser(prog="lidar_gt.finetune")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--base", required=True); b.add_argument("--labels", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--rotate-deg", type=float, default=0.0)
    t = sub.add_parser("train")
    t.add_argument("--head", required=True, choices=["anchorhead", "centerhead"])
    t.add_argument("--ms3d-root", default="LIDAR_Groundtruth/third_party/MS3D")
    t.add_argument("--python", default="python")
    t.add_argument("--cfg", default=None)            # head cfg path under MS3D tools (default: v3_rot45)
    t.add_argument("--extra-tag", default="gtft_v3_rot45")
    a = ap.parse_args()
    if a.cmd == "build":
        build_finetune_dataset(a.base, a.labels, a.out, a.rotate_deg)
    else:
        train_head(MS3DCfg(root=a.ms3d_root, python=a.python), a.head,
                   cfg_name=a.cfg, extra_tag=a.extra_tag)


if __name__ == "__main__":
    main()
