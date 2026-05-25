"""Run MS3D fusion (ensemble_kbf → tracks → temporal_refinement) for each
configured ensemble variant against the boreas_objects_phase1 source-detector
result.pkls.

Reads source result.pkls from
  MS3D/output/model_zoo/<src>/cfgs/<model>/default/eval/epoch_3/val/<eval_tag>_objects/result.pkl

For each variant, writes an ensemble_detections.txt (one row per source pkl
with vehicle/ped/cyclist weights), patches a ps_config.yaml to point at a
per-variant ps_labels dir + the boreas_objects dataset config, and runs the
4 fusion subprocs.

CLI:
    python -m scripts.run_ms3d_fusion_objects [--variants ms3d_plus expA ...]
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

MS3D = Path("/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D")
MS3D_PY = "/home/exi/miniconda3/envs/ms3d/bin/python"

# Where the boreas_objects source detector outputs live. eval_tag suffix
# "_objects". The epoch_<N> directory varies per pretrained checkpoint, so
# we glob it.
RESULT_GLOB = "{src_dir}/cfgs/{model}/default/eval/epoch_*/val/{src_tag}_custom{sweeps}xyzt_{tta}_objects/result.pkl"

DETECTORS = {
    "lyft_anchor":         ("lyft3xyzt",   "lyft_pretrained",
                            "lyft_voxel_rcnn_anchorhead_3f_xyzt_allcls",   "lyft"),
    "lyft_center":         ("lyft3xyzt",   "lyft_pretrained",
                            "lyft_voxel_rcnn_centerhead_3f_xyzt_allcls",   "lyft"),
    "nuscenes_anchor":     ("nusc10xyzt",  "nuscenes_pretrained",
                            "nuscenes_voxel_rcnn_anchorhead_10f_xyzt_allcls", "nuscenes"),
    "nuscenes_center":     ("nusc10xyzt",  "nuscenes_pretrained",
                            "nuscenes_voxel_rcnn_centerhead_10f_xyzt_allcls", "nuscenes"),
    "waymo_anchor":        ("waymo4xyzt",  "waymo_pretrained",
                            "waymo_voxel_rcnn_anchorhead_4f_xyzt_allcls",  "waymo"),
    "waymo_center":        ("waymo4xyzt",  "waymo_pretrained",
                            "waymo_voxel_rcnn_centerhead_4f_xyzt_allcls",  "waymo"),
    "waymo_pvrcnn_anchor": ("waymopv4xyzt","waymo_pretrained",
                            "waymo_pv_rcnn_plusplus_resnet_anchorhead_4f_xyzt_allcls", "waymo_pvrcnn"),
    "waymo_pvrcnn_center": ("waymopv4xyzt","waymo_pretrained",
                            "waymo_pv_rcnn_plusplus_resnet_centerhead_4f_xyzt_allcls", "waymo_pvrcnn"),
}
SWEEPS = (1, 2, 4)
TTAS = ("notta", "rwf_rwr")

# Per-source weights (vehicle / ped / cyc) for each variant.
# Each source is identified by the "src" tag (last field of DETECTORS).
VARIANTS = {
    "ms3d_plus": {
        # 36-path baseline: VoxelRCNN-only, weights w/l/n = 3/2/1.
        "include": {"waymo": 3, "lyft": 2, "nuscenes": 1},
    },
    "ms3d_expA": {
        # 7 detectors (with PP): waymo=3, lyft=2, nuscenes=1, pp=3
        # ("pp" isn't in our boreas_objects source set yet — drop PP variants here)
        "include": {"waymo": 3, "lyft": 2, "nuscenes": 1},
        "notes": "exact ms3d_expA needs PP-Waymo TTA pkls; running w/o PP for now",
    },
    "ms3d_expB": {
        "include": {"waymo": 1, "lyft": 1, "nuscenes": 1},
    },
    "ms3d_expC": {
        # 6 VoxelRCNN only, all equal — same as expB but explicit
        "include": {"waymo": 1, "lyft": 1, "nuscenes": 1},
    },
    "ms3d_expD": {
        # No Waymo VoxelRCNN
        "include": {"lyft": 2, "nuscenes": 1},
    },
    "ms3d_v1_pvrcnn_lyft_nus": {
        # 3-source: Lyft + nuScenes + Waymo PV-RCNN++
        "include": {"lyft": 1, "nuscenes": 1, "waymo_pvrcnn": 1},
    },
    "ms3d_v2_voxelrcnn_lyft_nus": {
        # 3-source: Lyft + nuScenes + Waymo VoxelRCNN
        "include": {"lyft": 1, "nuscenes": 1, "waymo": 1},
    },
    "ms3d_v3_pvrcnn_lyft_nus_321": {
        # Apples-to-apples sibling of ms3d_plus: same 3:2:1 weights but
        # swap Waymo VoxelRCNN -> Waymo PV-RCNN++
        "include": {"waymo_pvrcnn": 3, "lyft": 2, "nuscenes": 1},
    },
}


def source_pkls_for(srcs_to_weights: dict) -> list:
    """Build list of (abs_pkl_path, w_veh, w_ped, w_cyc) lines."""
    lines = []
    base = MS3D / "output" / "model_zoo"
    for det_name, (src_tag, src_dir, model, src) in DETECTORS.items():
        w = srcs_to_weights.get(src)
        if w is None:
            continue
        for sweeps in SWEEPS:
            for tta in TTAS:
                glob_pat = RESULT_GLOB.format(
                    src_dir=src_dir, model=model,
                    src_tag=src_tag, sweeps=sweeps, tta=tta)
                hits = sorted(base.glob(glob_pat))
                if not hits:
                    print(f"  WARN: missing {base / glob_pat}", file=sys.stderr)
                    continue
                # Take the latest epoch dir if multiple
                lines.append(f"{hits[-1]},{w},{w},{w}")
    return lines


def build_variant(name: str, spec: dict) -> Path:
    out_root = MS3D / "tools/cfgs/target_custom/label_generation/round1_objects" / name
    cfg_dir = out_root / "cfgs"
    ps_labels = out_root / "ps_labels"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    ps_labels.mkdir(parents=True, exist_ok=True)

    lines = source_pkls_for(spec["include"])
    if not lines:
        raise RuntimeError(f"variant {name}: no source pkls matched")
    ens_txt = cfg_dir / "ensemble_detections.txt"
    ens_txt.write_text("\n".join(lines) + "\n")
    print(f"[{name}] {len(lines)} voting paths -> {ens_txt}", file=sys.stderr)

    # Build ps_config.yaml: clone the round1 baseline + repoint DETS_TXT/SAVE_DIR/DATA_CONFIG_PATH
    base_ps = (MS3D / "tools/cfgs/target_custom/label_generation/round1/cfgs/ps_config.yaml").read_text()
    new_lines = []
    for ln in base_ps.splitlines():
        if ln.startswith("DETS_TXT:"):
            new_lines.append(f"DETS_TXT: {ens_txt}")
        elif ln.startswith("SAVE_DIR:"):
            new_lines.append(f"SAVE_DIR: {ps_labels}")
        elif ln.startswith("DATA_CONFIG_PATH:"):
            # Point at a boreas_objects-aware data config (we use the existing one;
            # MS3D fuse stages only need the dataset name and pose/seq pkl, which
            # the DATA_CONFIG file resolves via DATA_PATH).
            new_lines.append(f"DATA_CONFIG_PATH: {MS3D}/tools/cfgs/dataset_configs/custom_dataset_da_objects.yaml")
        else:
            new_lines.append(ln)
    ps_cfg = cfg_dir / "ps_config.yaml"
    ps_cfg.write_text("\n".join(new_lines) + "\n")
    return ps_cfg


def ensure_objects_data_config() -> None:
    """Create custom_dataset_da_objects.yaml pointing at boreas_objects_phase1
    if it doesn't already exist."""
    base = MS3D / "tools/cfgs/dataset_configs/custom_dataset_da.yaml"
    out = MS3D / "tools/cfgs/dataset_configs/custom_dataset_da_objects.yaml"
    if out.is_file():
        return
    txt = base.read_text()
    txt = txt.replace("DATA_PATH: '../data/boreas'",
                      "DATA_PATH: '../data/boreas_objects_phase1'")
    out.write_text(txt)
    print(f"[run_ms3d_fusion] wrote {out}", file=sys.stderr)


def run_fusion(name: str, ps_cfg: Path) -> int:
    log = ps_cfg.parent.parent / "fusion.log"
    with open(log, "w") as f:
        for args in (
            ["ensemble_kbf.py", "--ps_cfg", str(ps_cfg)],
            ["generate_tracks.py", "--ps_cfg", str(ps_cfg), "--cls_id", "1"],
            ["generate_tracks.py", "--ps_cfg", str(ps_cfg), "--cls_id", "1", "--static_veh"],
            ["generate_tracks.py", "--ps_cfg", str(ps_cfg), "--cls_id", "2"],
            ["temporal_refinement.py", "--ps_cfg", str(ps_cfg)],
        ):
            f.write(f"\n$ {MS3D_PY} {' '.join(args)}\n")
            f.flush()
            rc = subprocess.run([MS3D_PY, *args], cwd=str(MS3D / "tools"),
                                stdout=f, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                print(f"[{name}] FAILED on {args[0]} (rc={rc}); see {log}", file=sys.stderr)
                return rc
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=list(VARIANTS.keys()))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    ensure_objects_data_config()

    failed = []
    for name in args.variants:
        if name not in VARIANTS:
            print(f"unknown variant {name!r}; available: {list(VARIANTS)}", file=sys.stderr)
            return 2
        print(f"\n=== {name} ===", file=sys.stderr)
        ps_cfg = build_variant(name, VARIANTS[name])
        if args.dry_run:
            print(f"[{name}] dry-run: would run fusion on {ps_cfg}", file=sys.stderr)
            continue
        rc = run_fusion(name, ps_cfg)
        if rc == 0:
            final = ps_cfg.parent.parent / "ps_labels" / "final_ps_dict.pkl"
            print(f"[{name}] OK -> {final}", file=sys.stderr)
        else:
            failed.append(name)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
