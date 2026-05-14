"""Convert our PointPillars-Waymo (mmdet3d) per-frame JSON predictions into
the OpenPCDet `result.pkl` format that MS3D++'s `ensemble_kbf.py` expects.

This lets the existing PP-Waymo output participate as a Waymo-domain voice
in the MS3D++ ensemble without re-running detection.

OpenPCDet result.pkl schema: a pickled List[Dict], one per frame, with
columns matching how MS3D++'s `box_fusion_utils.load_src_paths_txt` parses
detection sets:

    {
        'frame_id':    str,                          # matches custom_dataset frame_id
        'name':        ndarray[N] dtype=object,      # 'Vehicle' / 'Pedestrian' / 'Cyclist'
        'score':       ndarray[N] dtype=float32,
        'boxes_lidar': ndarray[N, 7] dtype=float32,  # (x, y, z, dx, dy, dz, yaw)
        'pred_labels': ndarray[N] dtype=int64,       # 1/2/3 -> Vehicle/Ped/Cyc
    }

NOTE: MS3D++ applies SHIFT_COOR (default [0, 0, 2.0]) to point clouds during
inference, so the in-ensemble boxes from MS3D++'s own runs are in shifted
coordinates. Our PP-Waymo predictions are in unshifted lidar frame. To match,
we shift box centers UP by SHIFT_COOR.z before writing the pkl.

Also: our PP-Waymo predictions are filtered to vehicle classes only (see
registry.classes_keep). All boxes are mapped to 'Vehicle' (id 1).
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np


# Same shift MS3D++'s custom_dataset_da.yaml uses
_SHIFT_COOR = np.array([0.0, 0.0, 2.0], dtype=np.float32)


def _map_class_name(raw_name: str) -> str:
    n = raw_name.lower()
    if n in {"car", "truck", "bus", "trailer", "construction_vehicle", "vehicle"}:
        return "Vehicle"
    if n in {"pedestrian", "person", "ped"}:
        return "Pedestrian"
    if n in {"cyclist", "bicycle", "motorcycle"}:
        return "Cyclist"
    return "Vehicle"  # default for unknown vehicle-ish


def _class_id(name: str) -> int:
    return {"Vehicle": 1, "Pedestrian": 2, "Cyclist": 3}.get(name, 1)


def convert(
    preds_dir: str | Path,
    out_pkl: str | Path,
    frame_ids: Sequence[str] | None = None,
    apply_shift: bool = True,
) -> Path:
    """Convert all <frame_id>.json files in `preds_dir` into a single
    OpenPCDet-style result.pkl saved at `out_pkl`.

    If `frame_ids` is provided, only those frames are written and in that
    order. Otherwise we glob the dir and sort alphabetically (matches MS3D++'s
    natural sample ordering via sorted() filenames).
    """
    preds_dir = Path(preds_dir)
    out_pkl = Path(out_pkl)

    if frame_ids is None:
        json_files = sorted(preds_dir.glob("*.json"))
        frame_ids = [p.stem for p in json_files]

    out: List[dict] = []
    for fid in frame_ids:
        jpath = preds_dir / f"{fid}.json"
        if not jpath.is_file():
            out.append({
                "frame_id": str(fid),
                "name": np.array([], dtype=object),
                "score": np.zeros(0, dtype=np.float32),
                "boxes_lidar": np.zeros((0, 7), dtype=np.float32),
                "pred_labels": np.zeros(0, dtype=np.int64),
            })
            continue
        d = json.load(open(jpath))
        boxes = np.asarray(d["bboxes_3d"], dtype=np.float32).reshape(-1, 7)
        if apply_shift and boxes.size:
            boxes[:, :3] += _SHIFT_COOR
        scores = np.asarray(d["scores_3d"], dtype=np.float32)
        names_raw = d.get("label_names") or []
        names = np.array([_map_class_name(n) for n in names_raw], dtype=object)
        labels = np.array([_class_id(n) for n in names], dtype=np.int64)
        out.append({
            "frame_id": str(fid),
            "name": names,
            "score": scores,
            "boxes_lidar": boxes,
            "pred_labels": labels,
        })

    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_pkl, "wb") as f:
        pickle.dump(out, f)
    print(f"[ms3d_pp_waymo] wrote {out_pkl} with {len(out)} frames "
          f"({sum(len(e['name']) for e in out)} total boxes)")
    return out_pkl


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--preds-dir", required=True,
                   help="Directory containing per-frame <frame_id>.json files "
                        "(e.g. .../eric_viz_out/pointpillars_waymo_d5_car/preds)")
    p.add_argument("--out-pkl", required=True,
                   help="Output result.pkl path")
    p.add_argument("--no-shift", action="store_true",
                   help="Don't apply SHIFT_COOR (use if MS3D++ shift is disabled)")
    args = p.parse_args()
    convert(args.preds_dir, args.out_pkl, apply_shift=not args.no_shift)
