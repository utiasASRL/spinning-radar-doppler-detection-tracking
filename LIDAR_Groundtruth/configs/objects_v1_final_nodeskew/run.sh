#!/bin/bash
# objects_v1_final_nodeskew — deskew-off ablation of objects_v1_final (same lanes). Run the locked production pipeline on the 5 held-out
# boreas-objects-v1 test clips (one config per clip in this folder), in two lanes
# so the CPU stages of clip k overlap the GPU sweep of clip k+1:
#
#   gpu lane : build -> detect                       per clip, in order
#   cpu lane : (wait for detections) fuse -> mctrack -> ct_track   per clip, in order
#
# Every stage skips work whose output already exists, so re-running is safe.
#
#   usage: run.sh            # launch both lanes detached (setsid+nohup), logs in $LOGS
#          run.sh gpu|cpu    # run one lane in the foreground
set -u
REPO=/home/exi/Desktop/Eric_X_UTIAS_2026
PY=/home/exi/miniconda3/envs/ms3d/bin/python
CFGDIR=LIDAR_Groundtruth/configs/objects_v1_final_nodeskew
LOGS=/raid/exi/boreas-objects-v1/eval/final_pipeline_2026-09-11_nodeskew/logs
CLIPS="clip_test_000 clip_test_001 clip_test_002 clip_test_003 clip_test_004"
WAIT_MAX=$((4 * 3600))
cd "$REPO" || exit 1
export PYTHONPATH=LIDAR_Groundtruth/src
mkdir -p "$LOGS"

run() { "$PY" -u -m lidar_gt.cli "$1" --config "$CFGDIR/$2.yaml"; }

wait_for() {                       # until $1 exists, up to WAIT_MAX; 1 = timed out
    local waited=0
    until [ -e "$1" ]; do sleep 30; waited=$((waited + 30)); [ $waited -ge $WAIT_MAX ] && return 1; done
    return 0
}

case "${1:-}" in
gpu)
    for c in $CLIPS; do
        echo "[gpu] $(date +%T) $c build";  run build  "$c" || { echo "[gpu] $c build FAILED"; continue; }
        echo "[gpu] $(date +%T) $c detect"; run detect "$c" || echo "[gpu] $c detect FAILED"
    done
    echo "[gpu] $(date +%T) lane finished"
    ;;
cpu)
    for c in $CLIPS; do
        if ! wait_for "runs/objv1_final_nodeskew_$c/ensemble_detections.txt"; then
            echo "[cpu] $c: detections never appeared, skipping"; continue
        fi
        echo "[cpu] $(date +%T) $c fuse";     run fuse     "$c" || { echo "[cpu] $c fuse FAILED"; continue; }
        echo "[cpu] $(date +%T) $c mctrack";  run mctrack  "$c" || { echo "[cpu] $c mctrack FAILED"; continue; }
        echo "[cpu] $(date +%T) $c ct_track"; run ct_track "$c" || echo "[cpu] $c ct_track FAILED"
    done
    echo "[cpu] $(date +%T) lane finished"
    ;;
"")
    for lane in gpu cpu; do
        setsid nohup bash "$CFGDIR/run.sh" $lane > "$LOGS/lane_$lane.log" 2>&1 < /dev/null & disown
        echo "launched $lane lane (pid $!) -> $LOGS/lane_$lane.log"
    done
    ;;
*)
    echo "usage: $0 [gpu|cpu]" >&2; exit 2
    ;;
esac
