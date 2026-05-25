"""Build a CustomDataset workdir for the OOD skyway clip boreas-2024-12-04-11-45,
windowed to lidar indices [196, 402) so output frames 200-400 have full 4-sweep
history. No GT (annos empty). Poses from applanix/lidar_poses.csv (GPSTime key).
"""
from __future__ import annotations
import csv, pickle
from pathlib import Path
import numpy as np

CLIP = Path("/raid/exi/boreas-2024-12-04-11-45")
WORK = Path("/raid/exi/ms3d_workdir/boreas_skyway_ft")
MS3D_DATA = Path("/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/third_party/MS3D/data/boreas_skyway_ft")
LO, HI = 196, 402            # window (output range 200-400 + 4 leading sweeps)
SEQ = "skyway"


def load_poses():
    out = {}
    with open(CLIP / "applanix/lidar_poses.csv") as f:
        for row in csv.DictReader(f):
            ts = int(row["GPSTime"])
            x, y, z = float(row["easting"]), float(row["northing"]), float(row["altitude"])
            roll, pitch, heading = float(row["roll"]), float(row["pitch"]), float(row["heading"])
            cr, sr = np.cos(roll), np.sin(roll); cp, sp = np.cos(pitch), np.sin(pitch); ch, sh = np.cos(heading), np.sin(heading)
            Rx = np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]]); Ry = np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]]); Rz = np.array([[ch,-sh,0],[sh,ch,0],[0,0,1]])
            T = np.eye(4, dtype=np.float32); T[:3,:3] = Rz@Ry@Rx; T[:3,3] = [x,y,z]
            out[ts] = T
    return out


def main():
    poses = load_poses()
    ts_all = sorted(int(p.stem) for p in (CLIP/"lidar").glob("*.bin"))
    window = ts_all[LO:HI]
    print(f"clip lidar frames={len(ts_all)}  window=[{LO},{HI}) -> {len(window)} frames "
          f"(first={window[0]}, output 200-400 = workdir idx 4..{4+200})", flush=True)

    seq_dir = WORK / "sequences" / SEQ
    lidar_dir = seq_dir / "lidar"; lidar_dir.mkdir(parents=True, exist_ok=True)
    odom = np.zeros((len(window), 4, 4), dtype=np.float32)
    infos = []
    miss = 0
    for j, ts in enumerate(window):
        dst = lidar_dir / f"{ts}.npy"
        if not dst.is_file():
            pts = np.fromfile(str(CLIP/"lidar"/f"{ts}.bin"), dtype=np.float32).reshape(-1, 6)
            np.save(str(dst), pts[:, :3].astype(np.float32))
        odom[j] = poses.get(ts, np.eye(4, dtype=np.float32))
        if ts not in poses: miss += 1
        infos.append({
            "frame_id": str(ts), "timestamp": np.int64(ts),
            "point_cloud": {"lidar_sequence": SEQ, "sample_idx": j, "num_features": 3},
            "lidar_path": str(dst), "pose": odom[j],
            "annos": {"name": np.array([], dtype=object), "gt_boxes_lidar": np.zeros((0,7), np.float32)},
        })
    np.save(str(seq_dir/"lidar_odom.npy"), odom)
    with open(seq_dir/f"{SEQ}.pkl", "wb") as f:
        pickle.dump(infos, f)
    imgsets = WORK/"ImageSets"; imgsets.mkdir(parents=True, exist_ok=True)
    (imgsets/"train.txt").write_text(SEQ+"\n")
    (imgsets/"test.txt").write_text(SEQ+"\n")
    if not MS3D_DATA.exists():
        MS3D_DATA.symlink_to(WORK)
    print(f"built workdir at {WORK} (pose misses={miss}); symlinked {MS3D_DATA}", flush=True)
    print(f"output frame timestamps 200-400: {window[4]} .. {window[204]}", flush=True)


if __name__ == "__main__":
    main()
