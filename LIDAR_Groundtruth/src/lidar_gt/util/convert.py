"""Convert MCTrack / final_ps per-frame labels between the pickle format and
flat CSV / per-frame TXT (both directions, losslessly).

Target schema — the MCTrack-retracked ``final_ps_dict_mctrack.pkl``:

    { frame_ts(str): {
        "gt_boxes":        (N,9) float  [x, y, z, l, w, h, yaw, cls, score],
        "track_ids":       (N,)  int,
        "global_velocity": (N,2) float  [vx, vy] } }

Values are emitted EXACTLY as stored in the pkl — no frame transform, no yaw
sign flip — so pkl->csv->pkl and pkl->txt->pkl are identity round-trips. (The
boxes are therefore in the pkl's native frame: rotated-lidar / +42.5deg vehicle-
aligned, SHIFT_COOR-shifted z, standard-CCW yaw. Undo that with pipeline.load_labels
if you need the true lidar frame.)

Row schema, one line per box (same 12 columns for CSV and TXT):

    track_id  x y z  l w h  yaw  cls  score  vx vy

  track_id  persistent MCTrack track id (int)
  x y z     box center, meters (rotated-lidar frame; z is SHIFT_COOR-shifted +2.05)
  l w h     box extent length/width/height, meters
  yaw       heading, standard CCW, radians
  cls       two-tier confidence flag: +1 if score>=0.8 (confident) else -1
  score     MCTrack track-level score in [0,1]
  vx vy     MCTrack Kalman world-frame velocity, m/s

CSV is one file with the frame timestamp prepended in column 0 (header row
``frame,track_id,x,...``). TXT is one file per frame, ``<frame_ts>.txt`` (frame =
filename, Boreas labels_tracking/ style), space-separated, no frame column.

Frames with zero boxes: TXT writes an empty ``<frame>.txt`` (preserves the key);
CSV emits no rows for them, so csv->pkl omits zero-box frames (harmless — label
consumers treat a missing frame key as empty).

CLI:  python -m lidar_gt.util.convert {pkl2csv|csv2pkl|pkl2txt|txt2pkl} IN OUT
"""
from __future__ import annotations
import os
import pickle

import numpy as np

COLS = ["track_id", "x", "y", "z", "l", "w", "h", "yaw", "cls", "score", "vx", "vy"]


# ---- per-frame dict <-> flat rows ------------------------------------------
def _frame_to_rows(v: dict) -> list:
    """One frame's pkl value -> list of 12-tuples (track_id, x..yaw, cls, score, vx, vy)."""
    gb = np.asarray(v["gt_boxes"], dtype=np.float64).reshape(-1, 9)
    tid = np.asarray(v["track_ids"]).reshape(-1)
    vel = np.asarray(v["global_velocity"], dtype=np.float64).reshape(-1, 2)
    rows = []
    for i in range(len(gb)):
        x, y, z, l, w, h, yaw, cls, score = gb[i]
        rows.append((int(tid[i]), x, y, z, l, w, h, yaw, int(cls), score,
                     vel[i, 0], vel[i, 1]))
    return rows


def _rows_to_frame(rows: list) -> dict:
    """List of 12-tuples -> one frame's pkl value (gt_boxes/track_ids/global_velocity)."""
    n = len(rows)
    gb = np.zeros((n, 9), np.float64)
    tid = np.zeros(n, np.int64)
    vel = np.zeros((n, 2), np.float64)
    for i, r in enumerate(rows):
        tid[i] = r[0]
        gb[i, :7] = r[1:8]        # x, y, z, l, w, h, yaw
        gb[i, 7] = r[8]           # cls
        gb[i, 8] = r[9]           # score
        vel[i] = r[10:12]         # vx, vy
    return {"gt_boxes": gb, "track_ids": tid, "global_velocity": vel}


def _fmt(r: tuple) -> list:
    """12-tuple -> 12 exact-round-trip string tokens (repr() is shortest lossless float str)."""
    return ([str(int(r[0]))] + [repr(float(v)) for v in r[1:8]] +
            [str(int(r[8]))] + [repr(float(v)) for v in r[9:12]])


def _parse(tok: list) -> tuple:
    """12 string tokens -> 12-tuple."""
    return (int(tok[0]), *(float(t) for t in tok[1:8]),
            int(float(tok[8])), *(float(t) for t in tok[9:12]))


# ---- public conversions (input path, output path) --------------------------
def pkl_to_csv(pkl_path: str, csv_path: str) -> str:
    d = pickle.load(open(pkl_path, "rb"))
    with open(csv_path, "w") as f:
        f.write(",".join(["frame"] + COLS) + "\n")
        for frame, v in d.items():
            for r in _frame_to_rows(v):
                f.write(",".join([str(frame)] + _fmt(r)) + "\n")
    return csv_path


def csv_to_pkl(csv_path: str, pkl_path: str) -> str:
    frames: dict = {}
    with open(csv_path) as f:
        next(f)  # header
        for line in f:
            line = line.strip()
            if not line:
                continue
            tok = line.split(",")
            frames.setdefault(tok[0], []).append(_parse(tok[1:]))
    out = {frame: _rows_to_frame(rows) for frame, rows in frames.items()}
    pickle.dump(out, open(pkl_path, "wb"))
    return pkl_path


def pkl_to_txt(pkl_path: str, txt_dir: str) -> str:
    d = pickle.load(open(pkl_path, "rb"))
    os.makedirs(txt_dir, exist_ok=True)
    for frame, v in d.items():
        with open(os.path.join(txt_dir, f"{frame}.txt"), "w") as f:
            for r in _frame_to_rows(v):
                f.write(" ".join(_fmt(r)) + "\n")
    return txt_dir


def csv_to_txt(csv_path: str, txt_dir: str, frames=None) -> str:
    """CSV -> one ``<frame>.txt`` per frame (same columns, minus the frame column).
    ``frames`` (every frame id of the sequence) makes frames with no boxes come out
    as empty files instead of missing ones — a label folder should cover the clip."""
    rows: dict = {}
    with open(csv_path) as f:
        next(f)  # header
        for line in f:
            line = line.strip()
            if line:
                tok = line.split(",")
                rows.setdefault(tok[0], []).append(tok[1:])
    os.makedirs(txt_dir, exist_ok=True)
    for frame in (frames if frames is not None else rows):
        with open(os.path.join(txt_dir, f"{frame}.txt"), "w") as f:
            for tok in rows.get(str(frame), []):
                f.write(" ".join(tok) + "\n")
    return txt_dir


def txt_to_pkl(txt_dir: str, pkl_path: str) -> str:
    out = {}
    for name in sorted(os.listdir(txt_dir)):
        if not name.endswith(".txt"):
            continue
        rows = []
        with open(os.path.join(txt_dir, name)) as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(_parse(line.split()))
        out[name[:-4]] = _rows_to_frame(rows)
    pickle.dump(out, open(pkl_path, "wb"))
    return pkl_path


_MODES = {"pkl2csv": pkl_to_csv, "csv2pkl": csv_to_pkl,
          "pkl2txt": pkl_to_txt, "txt2pkl": txt_to_pkl, "csv2txt": csv_to_txt}


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    p.add_argument("mode", choices=list(_MODES))
    p.add_argument("input", help="input path (pkl file, csv file, or txt dir)")
    p.add_argument("output", help="output path (csv/pkl file, or txt dir)")
    a = p.parse_args()
    print(_MODES[a.mode](a.input, a.output))
