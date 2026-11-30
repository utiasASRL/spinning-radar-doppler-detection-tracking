#!/bin/bash
# zother batch orchestration — overlapping lanes over the 28 routes.
#
# Running build->detect->fuse->mctrack serially per route wastes most of the box: fusion
# uses ~19 of 40 cores and MCTrack ~1, yet each blocks the next route. These lanes overlap
# the stages across DIFFERENT routes instead (routes are independent; the only ordering
# that matters is fuse-before-mctrack WITHIN a route):
#
#   build            (CPU) : materializes each route's MS3D dataset, runs ahead of detect
#   detect           (GPU) : waits for each route's dataset, then runs the 12-view sweep
#   fuse <n> <i>     (CPU) : worker i of n; takes every n-th route, so two workers can run
#                            concurrently and can never touch the same route
#   mctrack <n> <i>  (CPU) : worker i of n, repeated sweeps; tracks any route whose final_ps exists and
#                            whose CSV does not. Exits once nothing is pending, or once the
#                            fuse workers are gone and a full sweep produced nothing.
#   cpu              (CPU) : legacy serial fuse+mctrack; kept as the final catch-up sweep,
#                            which also retries routes whose fusion failed.
#
# Every stage skips work whose output already exists, so re-running any lane is safe.
# Videos are NOT part of these lanes — they are rendered by the `ct_track` stage.
#
#   usage: run_lanes.sh {build|detect|cpu} | run_lanes.sh {fuse|mctrack|export} <num_workers> <worker_index>
#          run_lanes.sh fuse <num_workers> <worker_index>
set -u
REPO=/home/exi/Desktop/Eric_X_UTIAS_2026
CFG=LIDAR_Groundtruth/configs/zother/zother_ms3d.yaml
PY=/home/exi/miniconda3/envs/ms3d/bin/python
WAIT_MAX=$((8 * 3600))          # give up waiting on an upstream lane after 8 h, then
                                # skip the route; a later re-run of this lane retries it
cd "$REPO" || exit 1
export PYTHONPATH=LIDAR_Groundtruth/src

run() { "$PY" -u -m lidar_gt.cli "$@" --config "$CFG"; }

# "<sequence> <workdir>" per route, straight from the config (single source of truth)
mapfile -t ROUTES < <("$PY" -c "
import sys; sys.path.insert(0, 'LIDAR_Groundtruth/src')
from lidar_gt.util.config import PipelineCfg
for c in PipelineCfg.all_from_yaml('$CFG'):
    print(c.data.sequence, c.dataset.workdir)")

csv_of()  { echo "$(dirname "$2")/tracks/${1}_mctrack_lidarframe.csv"; }
final_of(){ echo "$2/ps/final_ps_dict.pkl"; }

# wait until $1 exists, up to WAIT_MAX; 0 = appeared, 1 = timed out
wait_for() {
    local target=$1 waited=0
    until [ -e "$target" ]; do
        sleep 60
        waited=$((waited + 60))
        [ $waited -ge $WAIT_MAX ] && return 1
    done
    return 0
}

# ---- mctrack lane: repeated sweeps, so it never has to guess when fusion lands ----
if [ "${1:-}" = "mctrack" ]; then
    NW=${2:-1}; WI=${3:-0}       # worker WI of NW: take every NW-th route (no two workers collide)
    while true; do
        pending=0; idx=0
        for entry in "${ROUTES[@]}"; do
            seq=${entry%% *}; workdir=${entry##* }
            j=$idx; idx=$((idx + 1))
            [ $((j % NW)) -eq "$WI" ] || continue
            [ -f "$(csv_of "$seq" "$workdir")" ] && continue
            if [ -f "$(final_of "$seq" "$workdir")" ]; then
                # never double-track a route another process already holds (e.g. an
                # orphan from a superseded single-worker mctrack lane)
                pgrep -f "cli mctrack --sequence $seq" > /dev/null && continue
                run mctrack --sequence "$seq"
            else
                pending=$((pending + 1))
            fi
        done
        [ "$pending" -eq 0 ] && { echo "[lane] mctrack: all routes done"; break; }
        # nothing left to wait for if no fuse worker is still producing final_ps
        if ! pgrep -f "run_lanes.sh fuse" > /dev/null; then
            echo "[lane] mctrack: $pending route(s) still unfused and no fuse worker alive — stopping"
            break
        fi
        sleep 600
    done
    exit 0
fi

# ---- export lane: ct_track (+ its video/labels) then transfer, per route ----------
# Repeated sweeps like the mctrack lane, because the last routes are still working their
# way through fuse/mctrack and a single-pass wait would time out on them.
if [ "${1:-}" = "export" ]; then
    NW=${2:-1}; WI=${3:-0}
    while true; do
        pending=0; idx=0
        for entry in "${ROUTES[@]}"; do
            seq=${entry%% *}; workdir=${entry##* }
            j=$idx; idx=$((idx + 1))
            [ $((j % NW)) -eq "$WI" ] || continue
            out="$(dirname "$workdir")"
            ls "$out"/transfer/*.csv > /dev/null 2>&1 && continue        # already delivered
            # never touch a route another worker already holds: repartitioning (e.g. 3 -> 6
            # workers) remaps routes, so an in-flight route can land on a different worker
            # and would otherwise be started twice into the same output dir.
            # pgrep uses ERE: \( and \| are LITERAL there, so BRE syntax silently never matches
            if pgrep -f "cli (ct_track|transfer) --sequence $seq" > /dev/null; then
                echo "[lane] $seq: already in flight elsewhere, skipping" >&2
                continue
            fi
            if [ -f "$(csv_of "$seq" "$workdir")" ]; then
                if ! ls "$out"/tracks/ct_track/*/CT_TRACK_*.csv > /dev/null 2>&1; then
                    run ct_track --sequence "$seq" || { echo "[lane] $seq: ct_track FAILED" >&2; continue; }
                fi
                run transfer --sequence "$seq" || echo "[lane] $seq: transfer FAILED" >&2
                # prune: ms3d/sequences is the materialised per-frame .npy dataset, 9.0 GB
                # of the 9.5 GB a route occupies, and it is only an input to detect. Once
                # transfer has landed, every deliverable is derived, so drop it and keep
                # ps/ (116 MB: final_ps_dict*.pkl et al) so fuse->mctrack->ct_track can be
                # redone without re-running the GPU sweep.
                if ls "$out"/transfer/*_radar.csv > /dev/null 2>&1; then
                    rm -rf "$workdir/sequences" && \
                        echo "[lane] $seq: pruned ms3d/sequences" >&2
                fi
            else
                pending=$((pending + 1))
            fi
        done
        [ "$pending" -eq 0 ] && { echo "[lane] export: all assigned routes done"; break; }
        if ! pgrep -f "run_lanes.sh (fuse|mctrack)" > /dev/null; then
            echo "[lane] export: $pending route(s) still have no MCTrack CSV and no upstream lane is alive — stopping" >&2
            break
        fi
        sleep 600
    done
    exit 0
fi

idx=0
for entry in "${ROUTES[@]}"; do
    seq=${entry%% *}
    workdir=${entry##* }
    i=$idx; idx=$((idx + 1))
    case "${1:-}" in
    build)
        run build --sequence "$seq"
        ;;
    detect)
        if wait_for "$workdir/sequences/$seq/$seq.pkl"; then
            run detect --sequence "$seq"
        else
            echo "[lane] $seq: dataset never appeared, skipping" >&2
        fi
        ;;
    fuse)
        # worker ${3} of ${2}: take every n-th route so workers never collide
        [ $((i % ${2:-1})) -eq "${3:-0}" ] || continue
        [ -f "$(final_of "$seq" "$workdir")" ] && continue
        if wait_for "runs/zother_$seq/ensemble_detections.txt"; then
            # belt-and-braces: never double-fuse a route another process already holds
            # (e.g. an orphaned run from the superseded serial lane)
            if pgrep -f "cli fuse --sequence $seq" > /dev/null; then
                echo "[lane] $seq: already being fused elsewhere, skipping" >&2
                continue
            fi
            run fuse --sequence "$seq"
        else
            echo "[lane] $seq: detections never appeared, skipping" >&2
        fi
        ;;
    cpu)
        # mctrack re-dumps the CSVs even when its pkl already exists, so a catch-up sweep
        # over finished routes rewrites files the export lane is concurrently reading.
        # Skip anything already tracked — that is all this lane could contribute anyway.
        [ -f "$(csv_of "$seq" "$workdir")" ] && continue
        if wait_for "runs/zother_$seq/ensemble_detections.txt"; then
            run fuse --sequence "$seq" && run mctrack --sequence "$seq"
        else
            echo "[lane] $seq: detections never appeared, skipping" >&2
        fi
        ;;
    *)
        echo "usage: $0 {build|detect|cpu|mctrack} | $0 fuse <num_workers> <worker_index>" >&2; exit 2
        ;;
    esac
done
echo "[lane] ${1:-} finished all ${#ROUTES[@]} routes"
