#!/bin/bash
# Full-route video render over every labelled route — zfull (28) + zother (31) +
# zfreeway3 (1) — both videos per route, written NEXT TO the 1-min highlights:
#
#   <seq>_lidarframe_full.mp4   lidar_gt `ct_video`   (ms3d env, existing CT_TRACK csv)
#   <seq>_radarframe_full.mp4   radar_det `transfer_video --full` (radar env)
#
# Worker i of n takes every n-th route (one global index across the three configs),
# so workers never collide. Each route skips a video whose _full mp4 already exists,
# so re-running a worker is safe. Renders are nice'd (shared box) and stage their
# frame jpgs under /raid (a full route is up to ~34k jpgs — too big for / x10).
#
#   usage: render_full_videos.sh <num_workers> <worker_index>
#          render_full_videos.sh seq <sequence>    # just that route, for a catch-up
#            after a failure: the sharded workers never revisit a route they passed.
#   launch (detached):
#     mkdir -p /raid/exi/fullvideo_logs
#     for i in $(seq 0 9); do
#       setsid nohup bash LIDAR_Groundtruth/configs/render_full_videos.sh 10 $i \
#         > /raid/exi/fullvideo_logs/w$i.log 2>&1 &
#     done
set -u
REPO=/home/exi/Desktop/Eric_X_UTIAS_2026
MS3D_PY=/home/exi/miniconda3/envs/ms3d/bin/python
RADAR_PY=/home/exi/miniconda3/envs/radar/bin/python
if [ "${1:-}" = "seq" ]; then
    ONLY=${2:?sequence}; NW=1; WI=0
else
    ONLY=""; NW=${1:?num_workers}; WI=${2:?worker_index}
fi
cd "$REPO" || exit 1
export PYTHONPATH=LIDAR_Groundtruth/src
export TMPDIR=/raid/exi/fullvideo_tmp        # per-video jpg staging (auto-cleaned)
mkdir -p "$TMPDIR"

CFGS="LIDAR_Groundtruth/configs/zfull/zfull_ms3d.yaml
LIDAR_Groundtruth/configs/zother/zother_ms3d.yaml
LIDAR_Groundtruth/configs/zother/zfreeway3_ms3d.yaml"

idx=0
for CFG in $CFGS; do
    mapfile -t ROUTES < <("$MS3D_PY" -c "
import sys; sys.path.insert(0, 'LIDAR_Groundtruth/src')
from lidar_gt.util.config import PipelineCfg
for c in PipelineCfg.all_from_yaml('$CFG'):
    print(c.data.sequence, c.data.root, c.export.dir, c.export.video,
          c.transfer.dir, c.transfer.video)")
    for entry in "${ROUTES[@]}"; do
        read -r seq root exp_dir exp_video tr_dir tr_video <<< "$entry"
        i=$idx; idx=$((idx + 1))
        if [ -n "$ONLY" ]; then
            [ "$seq" = "$ONLY" ] || continue
        else
            [ $((i % NW)) -eq "$WI" ] || continue
        fi
        echo "[fullvideo] route $i: $seq"
        if [ ! -f "${exp_video%.mp4}_full.mp4" ]; then
            nice -n 10 "$MS3D_PY" -u -m lidar_gt.cli ct_video --config "$CFG" --sequence "$seq" \
                || echo "[fullvideo] $seq: lidar video FAILED" >&2
        fi
        if [ ! -f "${tr_video%.mp4}_full.mp4" ]; then
            nice -n 10 "$RADAR_PY" -u -m radar_det.cli transfer_video \
                --root "$root" --seq "$seq" \
                --csv "$tr_dir/${seq}_radar.csv" \
                --src-csv "$exp_dir/ct_track/${seq}_mctrack_lidarframe/CT_TRACK_${seq}_mctrack_lidarframe.csv" \
                --out "${tr_video%.mp4}_full.mp4" --full \
                || echo "[fullvideo] $seq: radar video FAILED" >&2
        fi
    done
done
echo "[fullvideo] worker $WI/$NW done"
