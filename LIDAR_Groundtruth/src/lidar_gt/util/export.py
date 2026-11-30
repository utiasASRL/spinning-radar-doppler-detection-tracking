"""Stage 5 — turn the MCTrack labels into the deliverable label set.

    final_ps_dict_mctrack.pkl
      -> *_mctrack.csv                (native dump; rotated-lidar frame, convert.py)
      -> *_mctrack_lidarframe.csv     (TRUE lidar frame, pyboreas yaw, local velocity)
      -> ct_track  ->  CT_TRACK_*.csv  (continuous-time trajectory fit; ct_track's own
                                       SMOOTHED_/MERGED_ output minus the `cls` column,
                                       which it writes as a constant 1)
      -> labels_lidar/<frame>.txt     (one file per lidar frame, Boreas labels_* style;
                                       named to pair with transfer/labels_radar)
      -> <sequence>_lidarframe.mp4    (camera + BEV, boxes coloured by track id)

Frame conventions, all applied once in :func:`to_lidar_frame`:

  * **xy** — MS3D/MCTrack run in the +``rotate_deg`` vehicle-aligned frame; the
    rotation is undone (``R(-rotate_deg)``) so boxes land in the true lidar frame.
  * **yaw** — the pipeline carries the standard CCW heading; ``yaw_lidar =
    -(yaw_rot - rotate_deg)`` converts to pyboreas' ``phi_ol`` (opposite sign).
  * **z** — MS3D stores z with ``SHIFT_COOR`` (+2.05 m) still added, which puts the
    boxes ~2 m above the road. It is stripped here, so every artifact downstream of
    this CSV is in the true lidar frame and needs no magic offset.
  * **vx,vy** — MCTrack's Kalman velocity is world/ENU; it is rotated into the lidar
    frame (``C_enu_lidar^T @ [vx, vy, 0]``, x/y kept). Still ground-referenced, not
    ego-compensated: a parked car reads ~0.

ct_track is driven as a black box through its own ``scripts/smooth_trajectories.py``
(the ``ms3d`` env has it installed). It applies TWO score cutoffs, both in its own
config (not ours, so the run log records them):

  * ``mctrack.yaml: min_load_score`` (0.5) — which boxes are admitted as measurements.
    Deliberately below the final threshold so the fit has evidence to judge them on.
  * ``optimization.yaml: refine_score.min_refined_score`` (0.8) — after smoothing,
    each track's score is refined by how well its boxes fit their own trajectory, and
    whole tracks below this are dropped. This is the FINAL label threshold.

So a box surviving to the labels cleared 0.5 on MCTrack's score and belongs to a track
whose fit-refined score reached 0.8. ct_track writes ``cls`` as a constant 1.

CLI:  python -m lidar_gt.cli ct_track --config <yaml> [--sequence <name>]
"""
from __future__ import annotations
import csv
import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from . import convert
from .transforms import rot_z

HEADER = ["frame"] + convert.COLS


def to_lidar_frame(csv_in: str, csv_out: str, poses: Dict[str, np.ndarray],
                   rotate_deg: float, shift_z: float) -> str:
    """Rotated-lidar CSV -> true-lidar-frame CSV (see the module docstring for the
    four conventions). ``poses[frame]`` is the 4x4 T_enu_lidar of that frame."""
    R = rot_z(-rotate_deg)[:2, :2]
    with open(csv_in) as fi, open(csv_out, "w") as fo:
        r = csv.reader(fi)
        if next(r) != HEADER:
            raise ValueError(f"{csv_in}: unexpected header")
        fo.write(",".join(HEADER) + "\n")
        for row in r:
            frame = row[0]
            tid, x, y, z, l, w, h, yaw, cls, score, vx, vy = convert._parse(row[1:])
            x, y = R @ np.array([x, y])
            yaw = -(yaw - np.deg2rad(rotate_deg))
            z -= shift_z
            vx, vy = (poses[frame][:3, :3].T @ np.array([vx, vy, 0.0]))[:2]
            fo.write(",".join([frame] + convert._fmt(
                (tid, x, y, z, l, w, h, yaw, cls, score, vx, vy))) + "\n")
    return csv_out


def run_ct_track(csv_in: str, poses_csv: str, out_dir: str, ct_track_root: str,
                 python: str = "python", merge_tracks: bool = True,
                 max_threads: int = 10, rotate_deg: float = 0.0,
                 crop_range_m: float = 0.0) -> str:
    """Fit a continuous-time trajectory to every track. Returns the smoothed CSV
    (the merged one when ``merge_tracks``). Resumable: ct_track checkpoints each
    track, and rerunning with the same config skips what is already done."""
    root, out = Path(ct_track_root).resolve(), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "ct_track_config.yaml"
    cfg_path.write_text(
        f"detections_csv: {Path(csv_in).resolve()}\n"
        f"sensor_poses: {Path(poses_csv).resolve()}\n"
        f"output_dir: {out.resolve()}\n"
        f"max_threads: {max_threads}\n"
        f"merge_tracks: {str(bool(merge_tracks)).lower()}\n")
    # Log both cutoffs: ct_track admits boxes at min_load_score, then drops whole tracks
    # below min_refined_score once the fit has adjusted their score. Neither lives in our
    # repo, so the run log is the record of what was used.
    cfg_dir = root / "src" / "ct_track" / "config"
    ths = [l.strip() for f in ("mctrack.yaml", "optimization.yaml")
           for l in (cfg_dir / f).read_text().splitlines()
           if "min_load_score" in l or "min_refined_score" in l]
    print(f"[ct_track] smoothing {Path(csv_in).name}  ({'; '.join(ths)})", flush=True)
    # PYTHONUNBUFFERED: ct_track's per-track progress goes through a pipe on a detached
    # run, and block buffering would hide hours of progress behind an 8 KB boundary.
    subprocess.run([python, "smooth_trajectories.py", "--config", str(cfg_path)],
                   cwd=str(root / "scripts"), stdin=subprocess.DEVNULL, check=True,
                   env={**os.environ, "PYTHONUNBUFFERED": "1"})

    run_dir = out / Path(csv_in).stem
    name = Path(csv_in).name
    merged, smoothed = run_dir / f"MERGED_{name}", run_dir / f"SMOOTHED_{name}"
    result = merged if (merge_tracks and merged.exists()) else smoothed
    if not result.exists():
        raise FileNotFoundError(f"ct_track produced no {result}")
    final = run_dir / f"CT_TRACK_{name}"
    _drop_cls(result, final)
    note = "cls column dropped"
    if crop_range_m:
        n, d = _crop_perimeter(final, rotate_deg, crop_range_m)
        note += f", {d}/{n} boxes outside +/-{crop_range_m} m cropped"
    print(f"[ct_track] done -> {final}  (from {result.name}, {note})", flush=True)
    return str(final)


def _crop_perimeter(csv_path, rotate_deg: float, range_m: float):
    """Drop rows whose box CENTRE lies outside the detector's +/-range_m square.

    A label the detector cannot see from its own input is not learnable and biases
    training, and MS3D fusion plus MCTrack/ct_track all place boxes beyond the window:
    fusion attributes a detection across sweeps whose poses differ, and the trackers
    coast a track for MAX_UNMATCH_LENGTH frames after detections stop.

    The square is defined in the ``rotate_deg`` vehicle-aligned frame the detector runs
    in (POINT_CLOUD_RANGE), while this CSV is in the lidar frame — so each centre is
    rotated back before the test. Applied HERE, after ct_track, and deliberately not to
    the intermediates: cropping before the fit would change what ct_track smooths and
    merges rather than only filtering its output.
    """
    import numpy as np

    t = np.deg2rad(rotate_deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    tmp = str(csv_path) + ".part"
    n = kept = 0
    with open(csv_path) as fi, open(tmp, "w") as fo:
        header = next(fi)
        fo.write(header)
        ci = {h: i for i, h in enumerate(header.rstrip("\n").split(","))}
        for line in fi:
            if not line.strip():
                continue
            n += 1
            q = line.rstrip("\n").split(",")
            rx, ry = R @ (float(q[ci["x"]]), float(q[ci["y"]]))
            if max(abs(rx), abs(ry)) <= range_m:
                fo.write(line)
                kept += 1
    os.replace(tmp, csv_path)
    return n, n - kept


def _drop_cls(csv_in, csv_out) -> None:
    """Copy a ct_track CSV without its ``cls`` column. ct_track writes cls as a constant
    1 for every row, so the column carries no information; dropping it here keeps the
    two-tier flag (an MS3D/MCTrack concept) out of the delivered labels."""
    with open(csv_in) as fi, open(csv_out, "w") as fo:
        hdr = next(fi).rstrip("\n").split(",")
        keep = [i for i, h in enumerate(hdr) if h != "cls"]
        if len(keep) == len(hdr):
            raise ValueError(f"{csv_in}: no cls column to drop (header {hdr})")
        fo.write(",".join(hdr[i] for i in keep) + "\n")
        for line in fi:
            tok = line.rstrip("\n").split(",")
            if tok and tok[0]:
                fo.write(",".join(tok[i] for i in keep) + "\n")


def csv_to_labels(csv_path: str, txt_dir: str, frames: Optional[List[str]] = None) -> str:
    """CSV -> one ``<frame>.txt`` per lidar frame (columns as in the CSV, minus the
    frame column). ``frames`` lists every frame of the sequence so those with no
    surviving box still get an empty file, the way a Boreas label folder is laid out."""
    return convert.csv_to_txt(csv_path, txt_dir, frames)


def sample_segments(frames: List[str], labels: dict, n_segments: int,
                    seg_len: int) -> List[str]:
    """Pick a few short segments of a clip instead of rendering all of it.

    Half the segments are spread evenly over the clip (so the whole route is sampled,
    including the quiet stretches), half sit on the busiest windows (most boxes), which
    is where labelling problems actually show. Overlapping picks are unioned, so the
    result is a time-ordered frame list with no repeats.

    Rendering a full route costs hours per sequence and almost all of it is uneventful;
    this keeps the useful part at a few percent of the cost.
    """
    n = len(frames)
    if n_segments <= 0 or seg_len <= 0 or n <= n_segments * seg_len:
        return frames                                   # too short to be worth sampling
    counts = [len(labels.get(f, ())) for f in frames]
    cum = [0]
    for c in counts:
        cum.append(cum[-1] + c)
    win = [cum[i + seg_len] - cum[i] for i in range(n - seg_len + 1)]

    n_dense = n_segments // 2
    n_even = n_segments - n_dense
    starts: List[int] = []

    def far_enough(s, gap=seg_len):
        return all(abs(s - t) >= gap for t in starts)

    # Busiest windows, but kept 3 segments apart: a single traffic burst is usually
    # longer than seg_len, so a plain non-overlap rule spends every dense pick inside
    # one event and misses the others entirely.
    for s in sorted(range(len(win)), key=lambda i: -win[i]):
        if len(starts) >= n_dense:
            break
        if far_enough(s, 3 * seg_len):
            starts.append(s)
    for k in range(n_even):                                     # evenly spaced
        s = min(int((k + 0.5) * n / n_even) - seg_len // 2, n - seg_len)
        s = max(s, 0)
        if far_enough(s):
            starts.append(s)

    idx = sorted({i for s in starts for i in range(s, min(s + seg_len, n))})
    return [frames[i] for i in idx]


def render_video(csv_path: str, data, out_path: str, cfg,
                 frames: Optional[List[str]] = None, full: bool = False) -> str:
    """Camera + BEV video of the exported labels, in the true lidar frame.
    ``frames`` restricts (and orders) the render; default is the whole clip.
    ``full`` renders every frame — boxless ones included — with no sampling,
    so the mp4 is the continuous route at ``render.fps``."""
    from ..boxes import Boxes
    from ..video import VideoBuilder
    import cv2

    class _Stamped(VideoBuilder):
        """VideoBuilder that stamps the lidar-frame timestamp onto every frame."""

        def render_frame(self, frame_id, boxes, gt_boxes=None):
            frame = super().render_frame(frame_id, boxes, gt_boxes)
            txt = f"lidar t = {int(frame_id)} us  ({int(frame_id) / 1e6:.6f} s)"
            for color, thick in (((0, 0, 0), 5), ((255, 255, 255), 2)):
                cv2.putText(frame, txt, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            color, thick, cv2.LINE_AA)
            return frame

    labels = load_csv_boxes(csv_path)
    pool = list(frames) if frames is not None else data.frame_ids()
    if full:
        fids = pool
    else:
        fids = [f for f in pool if f in labels]
        n_all = len(fids)
        fids = sample_segments(fids, labels, cfg.export.video_segments,
                               cfg.export.video_segment_frames)
        if len(fids) < n_all:
            print(f"[video] sampling {len(fids)}/{n_all} frames "
                  f"({cfg.export.video_segments} segments x {cfg.export.video_segment_frames})",
                  flush=True)
    vb = _Stamped(data, fps=cfg.render.fps, score_thr=cfg.render.score_thr,
                  bev_lim=cfg.render.bev_lim, panels=cfg.render.panels,
                  front_color=tuple(cfg.render.front_color) if cfg.render.front_color else None,
                  show_score=cfg.render.show_score,
                  rotate_deg=0.0,                      # CSV is already in the lidar frame
                  show_velocity=True, color_by_id=True, velocity_frame="lidar",
                  bev_dpi=cfg.export.bev_dpi, id_fontsize=cfg.export.id_fontsize)
    return vb.build(labels, out_path, fids)


def _track_int(tid: str) -> int:
    """Track id as an int, for `Boxes` (colouring + labelling). ct_track now gives a
    merged track the lowest of its component ids (lineage lives in its ``merged_from``
    field), so ids are plain ints; the split guards the older convention, where a merged
    id was the concatenation ``"25+78"`` and would raise here."""
    return int(str(tid).split("+")[0])


def load_csv_boxes(csv_path: str) -> Dict[str, "object"]:
    """Lidar-frame CSV -> {frame_id: Boxes}. Columns are located by HEADER NAME, so this
    reads both the MCTrack CSV and the ct_track one (which has no ``cls``). The CSV yaw is
    pyboreas ``phi_ol``, negated back to the standard CCW heading `Boxes` expects; z needs
    no fixup (``to_lidar_frame`` already stripped SHIFT_COOR)."""
    from ..boxes import Boxes
    rows: Dict[str, list] = {}
    with open(csv_path) as f:
        r = csv.reader(f)
        col = {h: i for i, h in enumerate(next(r))}
        missing = [c for c in ("frame", "track_id", "x", "y", "z", "l", "w", "h", "yaw",
                               "score", "vx", "vy") if c not in col]
        if missing:
            raise ValueError(f"{csv_path}: missing columns {missing}")
        for row in r:
            if row:
                rows.setdefault(row[col["frame"]], []).append(row)

    def val(row, c):
        return float(row[col[c]])

    out = {}
    for frame, rs in rows.items():
        arr = np.array([[val(x, "x"), val(x, "y"), val(x, "z"), val(x, "l"),
                         val(x, "w"), val(x, "h"), -val(x, "yaw")] for x in rs])
        out[frame] = Boxes(arr, scores=[val(x, "score") for x in rs],
                           labels=["Vehicle"] * len(rs),
                           track_ids=[_track_int(x[col["track_id"]]) for x in rs],
                           velocities=[[val(x, "vx"), val(x, "vy")] for x in rs])
    return out


def run_csv(cfg) -> dict:
    """MCTrack pkl -> the two CSVs, for one sequence: the native dump (rotated-lidar
    frame) and the true-lidar-frame one that everything downstream consumes."""
    from ..data import BoreasData

    save_dir = Path(cfg.fusion["save_dir"])
    out_dir = Path(cfg.export.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pkl = save_dir / "final_ps_dict_mctrack.pkl"
    if not pkl.exists():
        raise FileNotFoundError(f"{pkl} missing — run `mctrack` first")

    data = BoreasData(cfg.data.root, cfg.data.sequence, deskew=cfg.data.deskew)
    raw_csv = out_dir / f"{cfg.data.sequence}_mctrack.csv"
    lidar_csv = out_dir / f"{cfg.data.sequence}_mctrack_lidarframe.csv"
    convert.pkl_to_csv(str(pkl), str(raw_csv))
    # poses for EVERY frame of the clip: the labels pkl is keyed by frame id and
    # need not respect a frame_range slice.
    to_lidar_frame(str(raw_csv), str(lidar_csv), {f: data.pose(f) for f in data.frame_ids()},
                   cfg.data.rotate_deg, cfg.fusion.get("shift_coor", 2.05))
    print(f"[export] {raw_csv.name} -> {lidar_csv.name} (lidar frame, z un-shifted)", flush=True)
    return {"raw_csv": str(raw_csv), "lidar_csv": str(lidar_csv)}


def run_export(cfg) -> dict:
    """The whole chain for one sequence. Returns the paths it produced."""
    from ..data import BoreasData

    paths = run_csv(cfg)
    lidar_csv = Path(paths["lidar_csv"])
    out_dir = Path(cfg.export.dir)
    data = BoreasData(cfg.data.root, cfg.data.sequence, deskew=cfg.data.deskew)
    frames = data.frame_ids()
    if cfg.data.frame_range:
        frames = frames[cfg.data.frame_range[0]:cfg.data.frame_range[1]]

    smoothed = run_ct_track(str(lidar_csv), str(Path(cfg.data.root) / cfg.data.sequence /
                                                "applanix" / "lidar_poses.csv"),
                            str(out_dir / "ct_track"), cfg.export.ct_track_root,
                            python=cfg.export.python, merge_tracks=cfg.export.merge_tracks,
                            max_threads=cfg.export.max_threads,
                            rotate_deg=cfg.data.rotate_deg,
                            crop_range_m=cfg.export.crop_range_m)

    labels = csv_to_labels(smoothed, str(out_dir / "labels_lidar"), frames)
    print(f"[export] labels -> {labels} ({len(frames)} frames)", flush=True)

    video = None
    if cfg.export.video:
        Path(cfg.export.video).parent.mkdir(parents=True, exist_ok=True)
        video = render_video(smoothed, data, cfg.export.video, cfg, frames)
        print(f"[export] video -> {video}", flush=True)
    return {**paths, "ct_track_csv": smoothed, "labels": labels, "video": video}


def run_video_full(cfg, force: bool = False) -> dict:
    """Full-route lidar-frame video from the EXISTING CT_TRACK csv — video only,
    no ct_track re-run. Every lidar frame is rendered (boxless ones too), so the
    mp4 is the continuous route; written next to ``export.video`` with a
    ``_full`` suffix, leaving the sampled highlight untouched."""
    from ..data import BoreasData
    from ..transfer import input_csv

    src = input_csv(cfg)
    if not src.exists():
        raise FileNotFoundError(f"{src} missing — run `ct_track` first")
    v = Path(cfg.export.video)
    out = v.with_name(v.stem + "_full" + v.suffix)
    if out.exists() and not force:
        print(f"[video] {out} exists -> skip", flush=True)
        return {"video": str(out)}

    data = BoreasData(cfg.data.root, cfg.data.sequence, deskew=cfg.data.deskew)
    frames = data.frame_ids()
    if cfg.data.frame_range:
        frames = frames[cfg.data.frame_range[0]:cfg.data.frame_range[1]]
    print(f"[video] full route: {len(frames)} frames -> {out}", flush=True)
    return {"video": render_video(str(src), data, str(out), cfg, frames, full=True)}
