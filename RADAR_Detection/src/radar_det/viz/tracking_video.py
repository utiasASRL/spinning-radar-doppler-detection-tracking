"""Tracking video: ground truth | this run's tracks, both on the radar power image.

One video per tracking run, over the SAME frozen segments every time (see
`_debug/scripts/make_video_segments.py`), so two runs can be compared by playing their
videos side by side. Both panels are the radar frame at the same instant, boxes coloured
by track id, so a missed vehicle, a phantom track, or an id that changes colour mid-clip
is visible directly.

Deliberately not the lidar|radar layout of the labelling pipeline's `*_radarframe.mp4`:
that one validates labels against the sensor they came from, whereas here the question is
how the run's tracks differ from the labels.

Runs in the `rafd` env (needs cv2 + RadarClip; no ct_track, no torch).
"""
from __future__ import annotations

import io
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402

from ..data.bev import BevGrid                                     # noqa: E402
from ..data.radar import RadarClip                                 # noqa: E402
from .transfer_video import TransferVideo, _read_csv, _to_boxes    # noqa: E402


class TrackingVideo(TransferVideo):
    """GT vs prediction on the radar image. Reuses TransferVideo's panel styling and
    velocity arrows; overrides construction because no lidar sweep is ever loaded."""

    def __init__(self, clip: RadarClip, grid: BevGrid, gt_labels: Dict[str, list],
                 pred_labels: Dict[str, list], fps: int = 4, dpi: int = 150,
                 id_fontsize: float = 5):
        self.clip, self.grid = clip, grid
        self.gt_labels, self.pred_labels = gt_labels, pred_labels
        self.fps, self.dpi, self.id_fontsize = fps, dpi, id_fontsize
        self.banner = ""

    def _panel(self, ax, fid: str, labels: Dict[str, list], name: str):
        power = self.clip.bev_image(fid)               # raw [0,1], the model's input
        ax.imshow(power.T[:, ::-1], origin="lower", cmap="gray", vmin=0.0, vmax=1.0,
                  extent=(-self.grid.range_m, self.grid.range_m,
                          -self.grid.range_m, self.grid.range_m))
        boxes = _to_boxes(labels.get(fid, []))
        if len(boxes):
            boxes.render_bev(ax, label_ids=True, id_fontsize=self.id_fontsize,
                             color_by_id=True)
            self._velocity_arrows(ax, boxes)
        self._style(ax, f"{name}  ({len(boxes)} boxes)")

    def render_frame(self, fid: str) -> np.ndarray:
        fig, axes = plt.subplots(1, 2, figsize=(16, 8), dpi=self.dpi)
        self._panel(axes[0], fid, self.gt_labels, "ground truth")
        self._panel(axes[1], fid, self.pred_labels, "tracked")
        fig.suptitle(f"{self.banner}   radar {fid}", color="white", fontsize=11, y=0.985)
        fig.subplots_adjust(left=0.05, right=0.98, top=0.92, bottom=0.06, wspace=0.12)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="black")
        plt.close(fig)
        buf.seek(0)
        return cv2.imdecode(np.frombuffer(buf.read(), np.uint8), cv2.IMREAD_COLOR)


def run_tracking_video(spec_path: str, tracks_dir: str, out: str, data_root: str,
                       range_m: float = 75.2, size: int = 1024, fps: int = 4,
                       dpi: int = 150, crf: int = 30) -> str:
    """Render every frozen segment into ONE mp4, in spec order."""
    spec = json.load(open(spec_path))
    grid = BevGrid(range_m=range_m, size=size)
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0

    with tempfile.TemporaryDirectory() as td:
        for si, seg in enumerate(spec["segments"], 1):
            seq = seg["seq"]
            pred_csv = Path(tracks_dir) / f"{seq}.csv"
            _glob = __import__("glob")
            gt_csv = next(iter(
                _glob.glob(f"/raid/exi/z_full_data/*/{seq}/outputs/transfer/{seq}_radar.csv")
                + _glob.glob(f"/raid/exi/z_other_boreas/*/{seq}/outputs/transfer/{seq}_radar.csv")),
                None)
            if not pred_csv.exists() or gt_csv is None:
                print(f"[tracking_video] segment {si}: missing csv for {seq}, skipping",
                      flush=True)
                continue
            clip = RadarClip(data_root, seq, grid)
            vid = TrackingVideo(clip, grid, _read_csv(gt_csv), _read_csv(str(pred_csv)),
                                fps=fps, dpi=dpi)
            vid.banner = f"[{si}/{spec['n_segments']}] {seg['area']} {seq}"
            for fid in seg["frames"]:
                cv2.imwrite(f"{td}/{n:06d}.jpg", vid.render_frame(fid))
                n += 1
            print(f"[tracking_video] segment {si}/{spec['n_segments']} "
                  f"{seg['area']:9s} {seq[-5:]}  {len(seg['frames'])} frames", flush=True)

        if n == 0:
            raise RuntimeError("no frames rendered")
        subprocess.run(["ffmpeg", "-y", "-framerate", str(fps), "-i", f"{td}/%06d.jpg",
                        "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", str(crf),
                        str(out_path)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"[tracking_video] {n} frames @ {fps} fps = {n/fps:.1f}s -> {out_path}",
          flush=True)
    return str(out_path)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks-dir", required=True, help="tracks/<run>/ with <seq>.csv files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--spec", default="/raid/exi/radar_track_out/eval_tracking/video_specs/video_segments.json")
    ap.add_argument("--data-root", default="/raid/exi/radar_track_out/data_root")
    ap.add_argument("--fps", type=int, default=4)
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--crf", type=int, default=30,
                    help="x264 quality; 30 keeps ids legible at ~28 MB/run "
                         "where 20 cost 81 MB, mostly encoding radar speckle")
    a = ap.parse_args()
    run_tracking_video(a.spec, a.tracks_dir, a.out, a.data_root, fps=a.fps,
                       dpi=a.dpi, crf=a.crf)


if __name__ == "__main__":
    main()
