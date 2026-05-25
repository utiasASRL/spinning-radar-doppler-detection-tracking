"""Run the 3 cross-domain source detectors needed for the ms3d_v3_pvrcnn_lyft_nus_321
ensemble (Lyft VoxelRCNN a/c, nuScenes VoxelRCNN a/c, Waymo PV-RCNN++ a/c) on the
OOD skyway workdir (boreas_skyway_ft), sweeps {1,2,4} x TTA {notta,rwf_rwr}.

36 result.pkls -> output/model_zoo/.../val/<tag>_skyway/result.pkl, fed to fusion
by build_skyway_ensemble. Fan across GPUs.
"""
from __future__ import annotations
import argparse, subprocess, sys, time, os
from pathlib import Path

MS3D_TOOLS = Path("/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/tools")
MS3D_PY = "/home/exi/miniconda3/envs/ms3d/bin/python"

DETECTORS = {
    "lyft_anchor":         ("lyft3xyzt", "lyft_pretrained", "lyft_voxel_rcnn_anchorhead_3f_xyzt_allcls"),
    "lyft_center":         ("lyft3xyzt", "lyft_pretrained", "lyft_voxel_rcnn_centerhead_3f_xyzt_allcls"),
    "nuscenes_anchor":     ("nusc10xyzt", "nuscenes_pretrained", "nuscenes_voxel_rcnn_anchorhead_10f_xyzt_allcls"),
    "nuscenes_center":     ("nusc10xyzt", "nuscenes_pretrained", "nuscenes_voxel_rcnn_centerhead_10f_xyzt_allcls"),
    "waymo_pvrcnn_anchor": ("waymopv4xyzt", "waymo_pretrained", "waymo_pv_rcnn_plusplus_resnet_anchorhead_4f_xyzt_allcls"),
    "waymo_pvrcnn_center": ("waymopv4xyzt", "waymo_pretrained", "waymo_pv_rcnn_plusplus_resnet_centerhead_4f_xyzt_allcls"),
    "waymo_voxel_anchor":  ("waymo4xyzt", "waymo_pretrained", "waymo_voxel_rcnn_anchorhead_4f_xyzt_allcls"),
    "waymo_voxel_center":  ("waymo4xyzt", "waymo_pretrained", "waymo_voxel_rcnn_centerhead_4f_xyzt_allcls"),
}
SWEEPS = [1, 2, 4]
TTA_VARIANTS = [(0, "notta"), (3, "rwf_rwr")]
DATA_PATH = "../data/boreas_skyway_ft"
EVAL_TAG_SUFFIX = "_skyway"


def cmd_for(src_tag, src_dir, model, sweeps, tta, tta_tag, bs):
    eval_tag = f"{src_tag}_custom{sweeps}xyzt_{tta_tag}{EVAL_TAG_SUFFIX}"
    return [MS3D_PY, "test.py",
            "--cfg_file", f"../model_zoo/{src_dir}/cfgs/{model}.yaml",
            "--ckpt", f"../model_zoo/{src_dir}/{model}.pth",
            "--eval_tag", eval_tag, "--target_dataset", "custom",
            "--sweeps", str(sweeps), "--batch_size", str(bs), "--use_tta", str(tta),
            "--set", "DATA_CONFIG_TAR.DATA_SPLIT.test", "train",
            "MODEL.POST_PROCESSING.EVAL_METRIC", "none",
            "DATA_CONFIG_TAR.DATA_PATH", DATA_PATH]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--log-dir", default="/raid/exi/eval/boreas_objects_v1/logs/skyway_sources")
    p.add_argument("--detectors", nargs="+", default=None, help="subset of DETECTORS keys to run")
    args = p.parse_args()
    log_dir = Path(args.log_dir); log_dir.mkdir(parents=True, exist_ok=True)

    dets = {k: v for k, v in DETECTORS.items() if (args.detectors is None or k in args.detectors)}
    variants = []
    for det, (src_tag, src_dir, model) in dets.items():
        for sw in SWEEPS:
            for tta, tta_tag in TTA_VARIANTS:
                variants.append((det, src_tag, src_dir, model, sw, tta, tta_tag))
    print(f"[skyway-src] {len(variants)} variants across GPUs {args.gpus}", file=sys.stderr)

    per_gpu = {g: [] for g in args.gpus}
    for i, v in enumerate(variants):
        per_gpu[args.gpus[i % len(args.gpus)]].append(v)

    procs = {}
    for g in args.gpus:
        lines = ["set +e"]   # don't abort the queue if one variant fails
        for det, src_tag, src_dir, model, sw, tta, tta_tag in per_gpu[g]:
            cmd = cmd_for(src_tag, src_dir, model, sw, tta, tta_tag, args.batch_size)
            lines.append(f"echo '=== GPU{g}: {det} sw={sw} {tta_tag} ==='")
            lines.append(" ".join(f'"{c}"' if " " in c else c for c in cmd))
        script = "\n".join(lines)
        log = log_dir / f"gpu{g}.log"
        procs[g] = subprocess.Popen(["bash", "-c", script], cwd=str(MS3D_TOOLS),
                                    env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)},
                                    stdout=open(log, "w"), stderr=subprocess.STDOUT)
        print(f"[skyway-src] GPU{g}: {len(per_gpu[g])} variants pid={procs[g].pid} -> {log}", file=sys.stderr)

    t0 = time.time(); fails = []
    for g, pr in procs.items():
        if pr.wait() != 0: fails.append(g)
    print(f"[skyway-src] done in {(time.time()-t0)/60:.1f}min  gpu-fails={fails}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
