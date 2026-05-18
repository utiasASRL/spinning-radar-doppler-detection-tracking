"""Convert a Boreas sequence into the MS3D++ "custom_dataset" on-disk format.

Layout produced (per MS3D++'s `AUTO_LABEL_YOUR_DATA.md`):

    <out_root>/<dataset_name>/
        sequences/
            <sequence_name>/
                lidar/<frame_ts>.pcd       # ASCII PCD, xyzi
                lidar_odom.npy             # (N, 4, 4) float32, T_world_lidar per frame
                <sequence_name>.pkl        # per-frame info list (this module writes it)
        ImageSets/
            train.txt                      # one line per sequence name
            val.txt                        # empty (we don't have ground truth)

Idempotent: skips conversion if `lidar/` already has the expected number of
.pcd files and `lidar_odom.npy` exists. Delete the target dir to force regen.

This adapter is the on-disk bridge; the MS3D++ pipeline reads from here.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Optional

import numpy as np

from lidar_gt.datasets.boreas import BoreasSequence


def _write_pcd_ascii(path: Path, xyzi: np.ndarray) -> None:
    """Write an ASCII PCD readable by open3d (used by MS3D++'s custom loader).

    open3d's `read_point_cloud(...).points` only reads xyz. The intensity
    column is written but won't reach the detector through this loader — it's
    re-introduced by the detector's per-sweep accumulation pipeline (which
    treats the missing channel as 0). This matches MS3D++'s assumption.
    """
    n = xyzi.shape[0]
    with open(path, "w") as f:
        f.write("# .PCD v0.7 - Point Cloud Data file format\n")
        f.write("VERSION 0.7\n")
        f.write("FIELDS x y z intensity\n")
        f.write("SIZE 4 4 4 4\n")
        f.write("TYPE F F F F\n")
        f.write("COUNT 1 1 1 1\n")
        f.write(f"WIDTH {n}\n")
        f.write("HEIGHT 1\n")
        f.write("VIEWPOINT 0 0 0 1 0 0 0\n")
        f.write(f"POINTS {n}\n")
        f.write("DATA ascii\n")
        # f-string formatting in a loop is slow; vectorize via np.savetxt
        np.savetxt(f, xyzi, fmt="%.6f %.6f %.6f %.4f")


def _boreas_bin_to_xyzi(bin_path: Path) -> np.ndarray:
    """Load Boreas 6-feat .bin and return (N, 4) [x, y, z, intensity_normalized]."""
    pts = np.fromfile(str(bin_path), dtype=np.float32).reshape(-1, 6)
    xyz = pts[:, :3]
    intensity = (pts[:, 3:4] / 255.0).astype(np.float32)
    return np.concatenate([xyz, intensity], axis=1)


def convert_boreas_to_ms3d(
    seq_root: str | Path,
    out_root: str | Path,
    dataset_name: str = "boreas",
    sequence_name: Optional[str] = None,
    max_frames: Optional[int] = None,
    start_frame: int = 0,
    force: bool = False,
    frame_ids: Optional[list] = None,
) -> dict:
    """Materialize MS3D++ custom_dataset layout for one Boreas sequence.

    Args:
        seq_root: Boreas sequence root, e.g. /raid/exi/boreas-2024-12-04-11-45
        out_root: where the MS3D++ dataset folder will be created
        dataset_name: folder name; passed to MS3D++ as the dataset directory
        sequence_name: name of this sequence inside the dataset. Defaults to
            the Boreas folder basename.
        max_frames: optional cap (for quick tests). Length of the slice.
        start_frame: 0-based index of the first Boreas frame to include.
        force: if True, re-convert even if outputs already exist
        frame_ids: when set, ONLY the listed lidar frame_ids (timestamps as
            strings, matching .bin filenames) are included in the converted
            dataset. Overrides start_frame / max_frames. Useful for restricting
            the MS3D source-detector pipeline to a labelled subset.

    Returns:
        dict with keys: dataset_dir, sequence_dir, pcd_dir, odom_path, n_frames
    """
    seq = BoreasSequence(seq_root)
    n_total = len(seq)
    if frame_ids is not None:
        fid_set = {str(f) for f in frame_ids}
        included_global_idx = [i for i in range(n_total)
                               if seq.get(i).frame_id in fid_set]
        if not included_global_idx:
            raise ValueError("frame_ids matched zero frames in sequence")
        # Pre-build per-included-frame global indices for downstream loops.
        included_idx_list = sorted(included_global_idx)
        n = len(included_idx_list)
        start, end = included_idx_list[0], included_idx_list[-1] + 1
    else:
        start = max(0, int(start_frame))
        end = n_total if max_frames is None else min(n_total, start + int(max_frames))
        n = end - start
        included_idx_list = list(range(start, end))

    dataset_dir = Path(out_root) / dataset_name
    seq_name = sequence_name or Path(seq_root).name
    seq_dir = dataset_dir / "sequences" / seq_name
    pcd_dir = seq_dir / "lidar"
    odom_path = seq_dir / "lidar_odom.npy"
    imagesets_dir = dataset_dir / "ImageSets"

    pcd_dir.mkdir(parents=True, exist_ok=True)
    imagesets_dir.mkdir(parents=True, exist_ok=True)

    # Idempotence check
    existing_pcds = sorted(pcd_dir.glob("*.pcd"))
    odom_ok = odom_path.is_file() and np.load(str(odom_path)).shape == (n, 4, 4)
    if not force and len(existing_pcds) == n and odom_ok:
        print(f"[ms3d_data] {seq_name}: already converted ({n} frames)")
    else:
        # Write per-frame .pcd files
        print(f"[ms3d_data] {seq_name}: converting {n} frames -> {pcd_dir}")
        for j, i in enumerate(included_idx_list):
            sample = seq.get(i)
            out_pcd = pcd_dir / f"{sample.frame_id}.pcd"
            if not force and out_pcd.is_file():
                continue
            xyzi = _boreas_bin_to_xyzi(sample.lidar_path)
            _write_pcd_ascii(out_pcd, xyzi)
            if (j + 1) % 100 == 0:
                print(f"  [{j+1}/{n}]")

        # Build (N, 4, 4) T_world_lidar from cached poses on the sequence
        poses = np.zeros((n, 4, 4), dtype=np.float32)
        missing = 0
        for j, i in enumerate(included_idx_list):
            ts = seq._lidar_ts[i]
            T = seq.get_pose(ts)
            if T is None:
                poses[j] = np.eye(4, dtype=np.float32)
                missing += 1
            else:
                poses[j] = T.astype(np.float32)
        if missing:
            print(f"[ms3d_data] WARNING: {missing} frames missing pose, used identity")
        np.save(str(odom_path), poses)
        print(f"[ms3d_data] wrote {odom_path} shape={poses.shape}")

    # ImageSets: list of sequence dirs
    train_txt = imagesets_dir / "train.txt"
    val_txt = imagesets_dir / "val.txt"
    # Read existing then add seq_name idempotently
    existing = set()
    if train_txt.is_file():
        existing = {ln.strip() for ln in open(train_txt) if ln.strip()}
    existing.add(seq_name)
    with open(train_txt, "w") as f:
        for s in sorted(existing):
            f.write(s + "\n")
    if not val_txt.is_file():
        val_txt.write_text("")
    print(f"[ms3d_data] ImageSets/train.txt now lists: {sorted(existing)}")

    # Per-sequence .pkl matching MS3D++'s create_infos schema. Avoids needing
    # their pcdet importable just to write this.
    pkl_path = seq_dir / f"{seq_name}.pkl"
    if force or not pkl_path.is_file():
        all_poses = np.load(str(odom_path))
        seq_info = []
        for j, i in enumerate(included_idx_list):
            ts = seq._lidar_ts[i]
            pcd_path = pcd_dir / f"{ts}.pcd"
            frame_info = {
                "frame_id": str(ts),
                "timestamp": np.int64(ts),
                "point_cloud": {
                    "lidar_sequence": seq_name,
                    "sample_idx": j,
                    "num_features": 3,
                },
                "lidar_path": str(pcd_path),
                "pose": all_poses[j].astype(np.float32),
                "annos": {
                    "name": np.array([], dtype=object),
                    "gt_boxes_lidar": np.empty((0, 7), dtype=np.float32),
                },
            }
            seq_info.append(frame_info)
        with open(pkl_path, "wb") as f:
            pickle.dump(seq_info, f)
        print(f"[ms3d_data] wrote {pkl_path} with {len(seq_info)} frames")
    else:
        print(f"[ms3d_data] .pkl already exists at {pkl_path}")

    return {
        "dataset_dir": str(dataset_dir),
        "sequence_dir": str(seq_dir),
        "pcd_dir": str(pcd_dir),
        "odom_path": str(odom_path),
        "n_frames": n,
        "sequence_name": seq_name,
    }


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--seq", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dataset-name", default="boreas")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    info = convert_boreas_to_ms3d(
        seq_root=args.seq,
        out_root=args.out,
        dataset_name=args.dataset_name,
        max_frames=args.max_frames,
        start_frame=args.start_frame,
        force=args.force,
    )
    print(info)
