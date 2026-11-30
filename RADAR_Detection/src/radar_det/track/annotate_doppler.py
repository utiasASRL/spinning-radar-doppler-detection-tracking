"""Add Doppler-estimated vx,vy columns to a detection CSV.

Runs over the detections already on disk -- no re-inference. The output is the same CSV
plus `vx,vy` in the RADAR frame, which `mctrack_radar --seed-velocity` then feeds to
MCTrack as the track-birth prior.

Boxes with no usable estimate (too few azimuths, no election majority, or every azimuth
past the 75 deg view gate) get [0,0] -- identical to the lidar MS3D->MCTrack prior, so
the fallback is the baseline rather than something new.

    python -m radar_det.track.annotate_doppler --dets IN.csv --out OUT.csv --data-root ROOT
"""
import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..util.doppler_velocity import DopplerVelocity, longitudinal_to_radar_xy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ego-source", choices=("gt", "doppler"), default="gt",
                    help="Ego velocity for target-Doppler extraction; doppler uses radar estimates.")
    ap.add_argument("--deadband", type=float, default=None)
    ap.add_argument("--gate-sweep", type=float, nargs="*", default=None, metavar="DEG",
                    help="sweep the |cos(theta - yaw)| view gate: one output CSV per angle "
                         "(the default is 75 deg). All angles share ONE pass over the radar "
                         "data, since the gate is applied after the expensive extraction. "
                         "--out is used as a stem: OUT_g<DEG>.csv")
    ap.add_argument("--routes", nargs="*", default=None,
                    help="sequences to annotate (default: every sequence in --dets); "
                         "boxes of other sequences keep [0,0]")
    ap.add_argument("--data-root", required=True,
                    help="Boreas root: radar scans are read from {data_root}/{seq}/radar")
    a = ap.parse_args()

    rows, header = [], None
    with open(a.dets) as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd]
    ci = {h: i for i, h in enumerate(header)}
    by_seq = defaultdict(lambda: defaultdict(list))          # seq -> frame -> [row idx]
    for k, r in enumerate(rows):
        by_seq[r[ci["seq"]]][r[ci["frame"]]].append(k)

    gates = a.gate_sweep or []
    cmins = [float(np.cos(np.radians(g))) for g in gates] or None
    nv = max(len(gates), 1)
    vel = np.zeros((nv, len(rows), 2))
    kw = {} if a.deadband is None else {"deadband": a.deadband}
    n_est = np.zeros(nv, dtype=int)
    vmax = np.zeros(nv)
    for seq in (a.routes if a.routes is not None else sorted(by_seq)):
        if seq not in by_seq:
            print(f"  {seq}: not in dets, skipping", flush=True)
            continue
        dv = DopplerVelocity(a.data_root, seq, ego_source=a.ego_source)
        frames = [f for f in dv.clip.frame_ids() if f in by_seq[seq]]
        t0 = time.time()
        for n, fid in enumerate(frames, 1):
            idx = by_seq[seq][fid]
            box = np.array([[float(rows[k][ci[c]]) for c in
                             ("x", "y", "z", "l", "w", "h", "yaw")] for k in idx])
            v = dv.estimate_frame(fid, box, cmins)
            v = v[None] if cmins is None else v
            for gi in range(nv):
                n_est[gi] += int(np.isfinite(v[gi]).sum())
                fin = v[gi][np.isfinite(v[gi])]
                if len(fin):
                    vmax[gi] = max(vmax[gi], float(np.abs(fin).max()))
                xy = longitudinal_to_radar_xy(v[gi], box[:, 6], **kw)
                for j, k in enumerate(idx):
                    vel[gi, k] = xy[j]
            if n % 500 == 0:
                print(f"  {seq[-5:]} {n}/{len(frames)} frames, {time.time()-t0:.0f}s",
                      flush=True)
        print(f"  {seq}: {len(frames)} frames done ({time.time()-t0:.0f}s)", flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    print(f"\n  {len(rows):,} boxes"
          f"\n  {'gate':>8s} {'estimated':>18s} {'non-zero prior':>18s} {'max |v_long|':>13s}")
    for gi in range(nv):
        out = a.out if not gates else (
            a.out[:-4] + f"_g{gates[gi]:g}.csv" if a.out.endswith(".csv")
            else f"{a.out}_g{gates[gi]:g}.csv")
        with open(out, "w") as f:
            w = csv.writer(f)
            w.writerow(header + ["vx", "vy"])
            for k, r in enumerate(rows):
                w.writerow(r + [repr(float(vel[gi, k, 0])), repr(float(vel[gi, k, 1]))])
        nz = int((np.abs(vel[gi]).sum(axis=1) > 0).sum())
        lab = f"{gates[gi]:g} deg" if gates else "75 deg"
        print(f"  {lab:>8s} {n_est[gi]:>9,} ({100*n_est[gi]/len(rows):4.1f}%) "
              f"{nz:>9,} ({100*nz/len(rows):4.1f}%) {vmax[gi]:>12.1f}  -> {out}")


if __name__ == "__main__":
    main()
