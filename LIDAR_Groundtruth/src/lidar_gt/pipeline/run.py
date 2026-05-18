"""Pipeline orchestration: detect -> track -> render -> (video).

Stages are independent so you can re-run later stages without re-running
inference (e.g. tweak viz, re-render from cached preds JSON).

Output layout per (sequence, model):
    <out_root>/<model_name>/
        preds/<frame_id>.json
        proj/<frame_id>.jpg
        bev/<frame_id>.jpg
        combined/<frame_id>.jpg
        video.mp4
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np
from tqdm import tqdm

from lidar_gt.datasets.boreas import BoreasSequence, load_boreas_points
from lidar_gt.detectors.base import Detections, Detector
from lidar_gt.detectors.registry import get as registry_get
from lidar_gt.io.preds import load_predictions, save_predictions
from lidar_gt.tracking.base import Tracker
from lidar_gt.tracking.identity import IdentityTracker
from lidar_gt.viz.bev import render_bev
from lidar_gt.viz.compose import compose_side_by_side
from lidar_gt.viz.project import render_projection


def _per_model_dirs(out_root: Path, model_name: str) -> dict:
    base = out_root / model_name
    dirs = {
        "preds": base / "preds",
        "proj": base / "proj",
        "bev": base / "bev",
        "combined": base / "combined",
        "video": base / "video.mp4",
    }
    for k, p in dirs.items():
        if k != "video":
            p.mkdir(parents=True, exist_ok=True)
    return dirs


def stage_detect(
    sequence: BoreasSequence,
    detector: Detector,
    out_root: Path,
    score_thr: float,
    max_frames: Optional[int] = None,
    skip_existing: bool = True,
    start_frame: int = 0,
    frame_id_whitelist: Optional[set] = None,
    apply_per_class_score_thr: bool = True,
) -> None:
    spec = registry_get(detector.name)
    dirs = _per_model_dirs(out_root, detector.name)

    # Offline/meta detectors (e.g. MS3D++) compute predictions for the whole
    # sequence in one batch before per-frame iteration begins.
    if hasattr(detector, "warmup"):
        detector.warmup(sequence, max_frames=max_frames)

    end = min(len(sequence), start_frame + max_frames) if max_frames else len(sequence)
    indices = list(range(max(0, start_frame), end))
    if frame_id_whitelist is not None:
        indices = [i for i in indices
                   if sequence.get(i).frame_id in frame_id_whitelist]
    use_multi_sweep = spec.multi_sweep > 1 and sequence.has_poses()
    if spec.multi_sweep > 1 and not sequence.has_poses():
        print(f"[detect] {detector.name} wants multi_sweep={spec.multi_sweep} but "
              "no lidar poses found; falling back to single-sweep.")
    for i in tqdm(indices, desc=f"detect[{detector.name}]"):
        frame = sequence.get(i)
        out_json = dirs["preds"] / f"{frame.frame_id}.json"
        if skip_existing and out_json.is_file():
            continue
        if use_multi_sweep:
            # nuScenes-trained models use a [-54, 54, -5, 3] point cloud range
            # and were trained on ~300-400k accumulated points (32-beam x 10 sweeps).
            # Boreas 128-beam is ~5x denser; cap points to match training density.
            pcd_range = spec.point_cloud_range or (-54.0, -54.0, -5.0, 54.0, 54.0, 3.0)
            pts = sequence.accumulated_sweeps(
                frame_index=i, num_sweeps=spec.multi_sweep,
                target_dim=spec.load_dim, pcd_range=pcd_range, max_points=400_000)
            det = detector(points=pts)
        else:
            det = detector(points_path=frame.lidar_path)
        det = det.filter_by_score(score_thr)
        if spec.classes_keep:
            det = det.filter_by_label_name(spec.classes_keep)
        if spec.score_thr_per_class and apply_per_class_score_thr:
            det = det.filter_by_per_class_score(
                spec.score_thr_per_class, default=score_thr)
        # Cross-class NMS runs after class filter so non-vehicle suppressions
        # never kill legitimate vehicle detections.
        det = det.cross_class_nms(iou_thr=0.3)
        save_predictions(out_json, frame.frame_id, detector.name, det,
                         track_ids=det.track_ids)


def stage_render(
    sequence: BoreasSequence,
    model_name: str,
    out_root: Path,
    *,
    tracker: Optional[Tracker] = None,
    bev_xy_lim: tuple = (-80, 80),
    target_height: int = 1024,
    score_thr: float = 0.0,
    max_frames: Optional[int] = None,
    start_frame: int = 0,
) -> None:
    dirs = _per_model_dirs(out_root, model_name)
    tracker = tracker or IdentityTracker()
    tracker.reset()

    end = min(len(sequence), start_frame + max_frames) if max_frames else len(sequence)
    indices = range(max(0, start_frame), end)
    for i in tqdm(list(indices), desc=f"render[{model_name}]"):
        frame = sequence.get(i)
        json_path = dirs["preds"] / f"{frame.frame_id}.json"
        if not json_path.is_file():
            continue
        det, _frame_id, _model, json_track_ids = load_predictions(json_path)
        if score_thr > 0:
            det = det.filter_by_score(score_thr)
        # If the JSON already carries persistent track IDs (e.g. from MS3D++),
        # use them directly instead of the per-frame IdentityTracker counter.
        if json_track_ids is not None and len(json_track_ids) == len(det):
            from lidar_gt.tracking.base import TrackedDetections
            tracked = TrackedDetections(detections=det, track_ids=list(json_track_ids))
        else:
            tracked = tracker.step(det, frame_meta={"frame_id": frame.frame_id})

        # Load points + image once per frame.
        points = load_boreas_points(frame.lidar_path, use_dim=4)

        bev = render_bev(
            points=points,
            bboxes_3d=tracked.detections.bboxes_3d,
            scores=tracked.detections.scores,
            track_ids=tracked.track_ids,
            xlim=bev_xy_lim, ylim=bev_xy_lim,
            title=f"{model_name}  frame {frame.frame_id}  ({len(tracked.detections)} boxes)",
        )
        cv2.imwrite(str(dirs["bev"] / f"{frame.frame_id}.jpg"),
                    cv2.cvtColor(bev, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])

        if frame.image_path is not None and frame.image_path.is_file():
            img_bgr = cv2.imread(str(frame.image_path))
            proj = render_projection(
                image_bgr=img_bgr,
                bboxes_3d=tracked.detections.bboxes_3d,
                lidar2img=frame.lidar2img,
                scores=tracked.detections.scores,
                track_ids=tracked.track_ids,
            )
            cv2.imwrite(str(dirs["proj"] / f"{frame.frame_id}.jpg"), proj,
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            combined = compose_side_by_side(proj, bev, target_height=target_height,
                                            camera_max_width=target_height * 2)
            cv2.imwrite(str(dirs["combined"] / f"{frame.frame_id}.jpg"), combined,
                        [cv2.IMWRITE_JPEG_QUALITY, 85])


def stage_video(
    out_root: Path,
    model_name: str,
    fps: int = 10,
    source: str = "combined",
) -> None:
    dirs = _per_model_dirs(out_root, model_name)
    src_dir = dirs[source]
    frames = sorted(src_dir.glob("*.jpg"))
    if not frames:
        print(f"[video] no frames in {src_dir}; skipping")
        return
    out_path = dirs["video"]
    list_file = src_dir / "_video_inputs.txt"
    with open(list_file, "w") as f:
        for fr in frames:
            f.write(f"file '{fr.name}'\n")
            f.write(f"duration {1.0/fps:.6f}\n")
        f.write(f"file '{frames[-1].name}'\n")  # ffmpeg quirk: repeat last frame
    cmd = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(list_file),
        "-vsync", "vfr",
        "-pix_fmt", "yuv420p",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        str(out_path),
    ]
    print("[video]", " ".join(cmd))
    subprocess.run(cmd, check=True)
    list_file.unlink(missing_ok=True)
    print(f"[video] wrote {out_path}")


def run_pipeline(
    seq_root: str | Path,
    out_root: str | Path,
    model_name: str,
    mmdet3d_root: str | Path,
    weights_dir: str | Path,
    *,
    stage: str = "all",
    score_thr: float = 0.3,
    device: str = "cuda:0",
    max_frames: Optional[int] = None,
    fps: int = 10,
    bev_lim: float = 80.0,
    frame_id_whitelist: Optional[set] = None,
    apply_per_class_score_thr: bool = True,
) -> None:
    seq = BoreasSequence(seq_root)
    out_root = Path(out_root)

    if stage in ("detect", "all"):
        from lidar_gt.detectors.registry import get as registry_get
        spec = registry_get(model_name)
        if spec.is_meta and spec.name == "ms3d_plus":
            from lidar_gt.detectors.ms3d_plus import MS3DPlusDetector
            ms3d_root = Path(mmdet3d_root).resolve().parent / "third_party" / "MS3D"
            detector = MS3DPlusDetector(
                spec=spec,
                ms3d_root=ms3d_root,
                workdir_root="/raid/exi/ms3d_workdir",
            )
        else:
            from lidar_gt.detectors.mmdet3d_lidar import MMDet3DLidarDetector
            detector = MMDet3DLidarDetector(
                model_name=model_name,
                mmdet3d_root=mmdet3d_root,
                weights_dir=weights_dir,
                device=device,
            )
        stage_detect(seq, detector, out_root, score_thr=score_thr, max_frames=max_frames,
                     frame_id_whitelist=frame_id_whitelist,
                     apply_per_class_score_thr=apply_per_class_score_thr)
    if stage in ("render", "all"):
        stage_render(seq, model_name, out_root, max_frames=max_frames,
                     bev_xy_lim=(-bev_lim, bev_lim))
    if stage in ("video", "all"):
        stage_video(out_root, model_name, fps=fps)
