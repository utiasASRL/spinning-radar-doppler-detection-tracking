"""Rebuild correct lidar_odom.npy for the fine-tune workdir's TEST clips using
pyboreas poses (the convention proven correct for MS3D tracking on phase1).

The original build_finetune_workdir.py used a hand-rolled R(heading) convention
that's ~90deg off. MS3D tracking needs correct world poses, so regenerate just
the test-clip pose files from pyboreas.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/src")
from lidar_gt.datasets.boreas import BoreasSequence

WORKDIR = Path("/raid/exi/ms3d_workdir/boreas_objects_finetune")
BOREAS_ROOT = "/raid/exi/boreas-objects-v1"


def main():
    print("[poses] loading BoreasSequence (pyboreas poses)...", flush=True)
    seq = BoreasSequence(BOREAS_ROOT)
    test_clips = open(WORKDIR / "ImageSets" / "test.txt").read().split()
    print(f"[poses] {len(test_clips)} test clips", flush=True)
    for clip in test_clips:
        seq_dir = WORKDIR / "sequences" / clip
        infos = pickle.load(open(seq_dir / f"{clip}.pkl", "rb"))
        n = len(infos)
        odom = np.zeros((n, 4, 4), dtype=np.float32)
        missing = 0
        for j, info in enumerate(infos):
            ts = int(info["frame_id"])
            P = seq.get_pose(ts)
            if P is None:
                odom[j] = np.eye(4, dtype=np.float32); missing += 1
            else:
                odom[j] = P.astype(np.float32)
            # also fix the per-frame pose stored in the info pkl
            info["pose"] = odom[j]
        np.save(str(seq_dir / "lidar_odom.npy"), odom)
        with open(seq_dir / f"{clip}.pkl", "wb") as f:
            pickle.dump(infos, f)
        print(f"[poses] {clip}: {n} frames rebuilt ({missing} missing)", flush=True)
    print("[poses] done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
