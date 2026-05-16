"""MS3DPlusDetector: meta-detector that runs the vendored MS3D++ pipeline.

Architectural shape (we treat MS3D++ as an offline batch process):

    detector = MS3DPlusDetector(...)
    detector.warmup(sequence)        # one-time per sequence: runs all stages
    detections = detector(frame.lidar_path)  # cheap dict lookup of cached results

`warmup()` does in order:
  1. Materialize Boreas data into MS3D++'s `custom_dataset` layout (via our
     adapters.ms3d_data).
  2. Stage the dataset config + ensemble_detections.txt to point at our paths.
  3. Subprocess each pretrained detector (Lyft + nuScenes VoxelRCNN, 4 models
     across multiple sweep counts + TTA variants) using their `tools/test.py`.
  4. Subprocess MS3D++'s `ensemble_kbf.py` -> initial pseudo-labels.
  5. Subprocess `generate_tracks.py` (veh_all + veh_static + ped) and
     `temporal_refinement.py` -> final pseudo-labels.
  6. Load the final pseudo-label .pkl into per-frame Detections cached on `self`.

`__call__()` returns the cached Detections for a given frame.

Lives in our `openmmlab` env's lidar_gt package; subprocesses use a separate
`ms3d` conda env (different PyTorch/CUDA stack).
"""
from __future__ import annotations

import os
import pickle
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .base import Detections, Detector
from .registry import ModelSpec


# nuScenes/Waymo-style class names emitted by MS3D++ -> our internal lowercase
_CLASS_NAME_MAP = {
    "Vehicle": "car",
    "vehicle": "car",
    "Car": "car",
    "car": "car",
    "Truck": "truck",
    "truck": "truck",
    "Bus": "bus",
    "bus": "bus",
    "Pedestrian": "pedestrian",
    "pedestrian": "pedestrian",
    "Cyclist": "cyclist",
    "cyclist": "cyclist",
}


class MS3DPlusDetector(Detector):
    """Run the vendored MS3D++ offline pipeline against a sequence and serve
    refined pseudo-labels as per-frame Detections."""

    name = "ms3d_plus"

    def __init__(
        self,
        spec: ModelSpec,
        ms3d_root: str | Path,
        workdir_root: str | Path,
        ms3d_python: str | Path = "/home/exi/miniconda3/envs/ms3d/bin/python",
        dataset_name: str = "boreas",
        target_cfg_dir: str = "tools/cfgs/target_custom/label_generation/round1",
        skip_existing: bool = True,
        final_pkl_override: str | Path | None = None,
    ):
        self.spec = spec
        self.ms3d_root = Path(ms3d_root).resolve()
        self.workdir_root = Path(workdir_root).resolve()
        self.ms3d_python = str(Path(ms3d_python).resolve())
        self.dataset_name = dataset_name
        self.target_cfg_dir = target_cfg_dir
        self.skip_existing = skip_existing
        # When set, load pseudo-labels directly from this pkl instead of
        # re-running the MS3D++ pipeline (used for ablation experiments).
        self.final_pkl_override = Path(final_pkl_override).resolve() if final_pkl_override else None
        self._cache: Dict[str, Detections] = {}
        self._warmed = False

    # ---------- public API ----------

    def warmup(self, sequence, max_frames: Optional[int] = None) -> None:
        """Run the full MS3D++ pipeline once for the given sequence (idempotent)."""
        if self._warmed:
            return

        final_pkl = self._final_pkl_path()
        seq_workdir = (self.workdir_root / self.dataset_name / "sequences" / Path(sequence.root).name)
        if self.skip_existing and final_pkl.is_file():
            print(f"[ms3d_plus] reusing cached pseudo-labels at {final_pkl}")
            self._cache = self._load_pseudo_labels(
                final_pkl, sequence_name=Path(sequence.root).name,
                sequence_root=seq_workdir)
            self._warmed = True
            return

        # 1. Boreas -> MS3D++ custom_dataset
        from lidar_gt.adapters.ms3d_data import convert_boreas_to_ms3d
        adapter_info = convert_boreas_to_ms3d(
            seq_root=str(sequence.root),
            out_root=str(self.workdir_root),
            dataset_name=self.dataset_name,
            max_frames=max_frames,
        )

        # 2. Symlink so MS3D++ sees our data at the expected `data/` path
        ms3d_data_link = self.ms3d_root / "data" / self.dataset_name
        ms3d_data_link.parent.mkdir(parents=True, exist_ok=True)
        if ms3d_data_link.is_symlink() or ms3d_data_link.exists():
            ms3d_data_link.unlink()
        ms3d_data_link.symlink_to(Path(adapter_info["dataset_dir"]))
        print(f"[ms3d_plus] symlink {ms3d_data_link} -> {adapter_info['dataset_dir']}")

        # 3. Run each component detector to produce result.pkl files
        self._run_component_detectors()

        # 4. Run ensemble + refinement
        final_pkl = self._run_ms3d_fusion()

        # 5. Parse and cache
        self._cache = self._load_pseudo_labels(
            final_pkl, adapter_info["sequence_name"],
            sequence_root=Path(adapter_info["sequence_dir"]))
        self._warmed = True
        print(f"[ms3d_plus] warmup complete. Cached {len(self._cache)} frames.")

    def __call__(self, points_path=None, points=None) -> Detections:
        if not self._warmed:
            raise RuntimeError("MS3DPlusDetector.warmup(sequence) must be called first")
        if points_path is None:
            raise ValueError("MS3DPlusDetector expects a points_path (frame_id is derived from it)")
        frame_id = Path(points_path).stem
        return self._cache.get(frame_id, self._empty_detections())

    # ---------- internals ----------

    @staticmethod
    def _empty_detections() -> Detections:
        return Detections(
            bboxes_3d=np.zeros((0, 7), dtype=np.float32),
            scores=np.zeros(0, dtype=np.float32),
            labels=np.zeros(0, dtype=np.int64),
            label_names=[],
        )

    def _final_pkl_path(self) -> Path:
        if self.final_pkl_override is not None:
            return self.final_pkl_override
        return (self.ms3d_root / self.target_cfg_dir / "ps_labels" / "final_ps_dict.pkl")

    # SHIFT_COOR applied during inference shifts points by +[0,0,2], so output
    # boxes are at z = (true_lidar_z + 2). We undo it when parsing.
    SHIFT_Z = 2.0

    def _run_component_detectors(self) -> List[Path]:
        """Run the component detectors via MS3D++'s test.py. Returns the
        list of result.pkl paths to feed into ensemble_kbf."""
        scripts = (Path(self.ms3d_root) / self.target_cfg_dir / "scripts" / "generate_ensemble_preds.sh")
        cwd = str(self.ms3d_root / "tools")
        env = self._make_subprocess_env()
        # The shipped script uses '/MS3D/...' absolute paths -- patch to ours.
        self._patch_run_paths_in_scripts()
        print(f"[ms3d_plus] running ensemble preds via {scripts}")
        subprocess.run(["bash", str(scripts)], cwd=cwd, env=env, check=True)
        # Collect result.pkl paths from the eval folders
        ensemble_txt = (Path(self.ms3d_root) / self.target_cfg_dir / "cfgs" / "ensemble_detections.txt")
        results = []
        for ln in ensemble_txt.read_text().splitlines():
            if not ln.strip() or ln.startswith("#"):
                continue
            results.append(Path(ln.split(",")[0]))
        return results

    def _patch_run_paths_in_scripts(self) -> None:
        """Replace hardcoded /MS3D/... paths in their bash scripts with our absolute path."""
        scripts_dir = Path(self.ms3d_root) / self.target_cfg_dir / "scripts"
        # Walk every shell script under scripts_dir and replace '/MS3D' -> absolute path
        for sh in scripts_dir.rglob("*.sh"):
            txt = sh.read_text()
            new = txt.replace("/MS3D/", str(self.ms3d_root) + "/")
            if new != txt:
                sh.write_text(new)
        # Same for ensemble_detections.txt and ps_config.yaml
        for f in (scripts_dir.parent / "cfgs").iterdir():
            if not f.is_file():
                continue
            txt = f.read_text()
            new = txt.replace("/MS3D/", str(self.ms3d_root) + "/")
            if new != txt:
                f.write_text(new)

    def _run_ms3d_fusion(self, results_paths: List[Path]) -> Path:
        """Run MS3D++'s ensemble_kbf -> generate_tracks (3x) -> temporal_refinement.
        Returns the path to final_ps_dict.pkl."""
        env = self._make_subprocess_env()
        cwd = str(self.ms3d_root / "tools")
        ps_cfg = str(Path(self.ms3d_root) / self.target_cfg_dir / "cfgs" / "ps_config.yaml")

        scripts_dir = Path(self.ms3d_root) / self.target_cfg_dir / "scripts"
        run_ms3d = scripts_dir / "run_ms3d.sh"
        print(f"[ms3d_plus] running MS3D++ fusion via {run_ms3d}")
        subprocess.run(["bash", str(run_ms3d)], cwd=cwd, env=env, check=True)

        # final_ps_dict.pkl lives in ps_labels/ next to scripts/cfgs
        ps_labels_dir = scripts_dir.parent / "ps_labels"
        candidates = sorted(ps_labels_dir.glob("final_ps_dict.pkl"))
        if not candidates:
            candidates = sorted(ps_labels_dir.glob("*.pkl"))
        if not candidates:
            raise RuntimeError(f"No ps_labels found in {ps_labels_dir}")
        return candidates[-1]

    # Ego footprint to filter post-hoc — boxes whose center falls inside
    # this xy bubble are considered to be the Boreas ego vehicle itself
    # (Chrysler Pacifica research van ~5m x 2m).
    # Widened from initial (2.8, 1.5) — Boreas's "ego bubble" includes hood
    # corners + side mirrors that bleed up to ~3m forward and ~2.7m laterally,
    # producing low-confidence car-sized FPs at (+1.5 to +2.5, +1.5 to +2.5).
    EGO_HALF_X = 3.5
    EGO_HALF_Y = 3.0

    def _load_pseudo_labels(self, pkl_path: Path, sequence_name: str = "",
                            sequence_root: Optional[Path] = None) -> Dict[str, Detections]:
        """Read MS3D++'s final_ps_dict.pkl and convert into per-frame Detections.

        Their schema (from `temporal_refinement.py`): dict keyed by `frame_id`
        (string), each value contains a numpy `gt_boxes` array of shape (N, 9)
        with cols [x, y, z, dx, dy, dz, yaw, class_id, score]. Class IDs:
        1=Vehicle, 2=Pedestrian, 3=Cyclist.

        Also looks up real MS3D++ track IDs from `tracks_world_veh_all.pkl` (and
        the pedestrian variant) sitting alongside `final_ps_dict.pkl`, and
        attaches them to each pseudo-label box via xy-nearest-neighbor match.
        """
        with open(pkl_path, "rb") as f:
            ps_dict = pickle.load(f)
        # If the pkl already carries per-frame track_ids (e.g. written by the
        # DetZero converter), skip the xy-NN bridge entirely — those IDs are
        # authoritative and stable. Otherwise fall back to the bridge.
        first_entry = next(iter(ps_dict.values()), {}) if ps_dict else {}
        has_explicit_tids = isinstance(first_entry, dict) and ("track_ids" in first_entry)
        track_lookup = {} if has_explicit_tids else self._build_track_lookup(pkl_path.parent, sequence_root)

        out: Dict[str, Detections] = {}
        for frame_id, entry in ps_dict.items():
            arr = entry.get("gt_boxes", None) if isinstance(entry, dict) else entry
            if arr is None or len(arr) == 0:
                out[str(frame_id)] = self._empty_detections()
                continue
            arr = np.asarray(arr, dtype=np.float32)
            explicit_tids = entry.get("track_ids", None) if (has_explicit_tids and isinstance(entry, dict)) else None
            # MS3D++ uses negative class_id as a "static vehicle" marker
            # (same class, different track lifecycle). Treat as vehicle.
            class_raw = arr[:, 7] if arr.shape[1] > 7 else np.zeros(len(arr))
            class_ids = np.abs(class_raw).astype(np.int64)
            scores = arr[:, 8].astype(np.float32) if arr.shape[1] > 8 else np.ones(len(arr), dtype=np.float32)
            # Undo SHIFT_COOR applied during inference so boxes are in lidar frame again
            boxes = arr[:, :7].copy()
            boxes[:, 2] -= self.SHIFT_Z
            class_names = []
            for cid in class_ids:
                if cid == 1:
                    class_names.append("car")
                elif cid == 2:
                    class_names.append("pedestrian")
                elif cid == 3:
                    class_names.append("cyclist")
                else:
                    class_names.append("unknown")

            # Track IDs: prefer explicit per-frame IDs from the pkl (DetZero
            # converter writes these); otherwise xy-NN bridge against
            # tracks_world_*.pkl with synthetic-ID fallback.
            if explicit_tids is not None and len(explicit_tids) == len(boxes):
                tids: List[int] = [int(t) for t in np.asarray(explicit_tids).tolist()]
            else:
                UNTRACKED_BASE = 10_000_000
                cands = track_lookup.get(str(frame_id), [])
                tids = []
                untracked_counter = 0
                for b in boxes:
                    best_id, best_d = None, 3.5
                    for tid, (tx, ty) in cands:
                        d = float(np.hypot(b[0] - tx, b[1] - ty))
                        if d < best_d:
                            best_d = d; best_id = int(tid)
                    if best_id is None:
                        tids.append(UNTRACKED_BASE + untracked_counter)
                        untracked_counter += 1
                    else:
                        tids.append(best_id)

            # Ego post-filter: drop boxes whose center is inside the ego footprint.
            keep = np.array([
                not (abs(b[0]) < self.EGO_HALF_X and abs(b[1]) < self.EGO_HALF_Y)
                for b in boxes
            ], dtype=bool)
            if not keep.all():
                boxes = boxes[keep]
                scores = scores[keep]
                class_ids = class_ids[keep]
                class_names = [n for n, k in zip(class_names, keep) if k]
                tids = [t for t, k in zip(tids, keep) if k]

            out[str(frame_id)] = Detections(
                bboxes_3d=boxes,
                scores=scores,
                labels=np.maximum(class_ids - 1, 0).astype(np.int64),
                label_names=class_names,
                track_ids=tids,
            )
        return out

    def _build_track_lookup(self, ps_labels_dir: Path,
                            sequence_root: Optional[Path]) -> Dict[str, list]:
        """Read tracks_world_*.pkl files and build per-frame lookup of
        {frame_id: [(track_id, (x_lidar, y_lidar)), ...]}.

        Track boxes are stored in WORLD coords. We transform to lidar frame using
        the per-frame T_world_lidar pose. SHIFT_COOR (+z=2) doesn't change xy.
        """
        out: Dict[str, list] = {}
        if sequence_root is None:
            return out
        # Load sequence poses keyed by frame_id (=timestamp string)
        odom_path = sequence_root / "lidar_odom.npy"
        seq_pkl = next(sequence_root.glob("*.pkl"), None)
        if not odom_path.is_file() or seq_pkl is None:
            print("[ms3d_plus] track lookup: missing odom/pkl; skipping track IDs")
            return out
        poses = np.load(str(odom_path))
        seq_info = pickle.load(open(seq_pkl, "rb"))
        fid_to_pose = {str(s["frame_id"]): poses[s["point_cloud"]["sample_idx"]] for s in seq_info}

        # Three track files to consume:
        #  - tracks_world_veh_all.pkl    : dynamic-config SimpleTrack (raw KF).
        #  - tracks_world_veh_static.pkl : static-config SimpleTrack tracks; after
        #    temporal_refinement these dicts carry `frameid_to_propboxes`, the
        #    rolling-KDE + gap-propagated box per frame. update_ps reads this
        #    for static cars, so we must too — otherwise our xy-NN bridge finds
        #    nothing for static vehicles and they get UNTRACKED IDs.
        #  - tracks_world_ped.pkl       : pedestrian tracks.
        #
        # SimpleTrack runs separately for each source and starts every track
        # counter at 0 — so veh_all.3 / veh_static.3 / ped.3 are three different
        # cars. To stop the displayed ID from flipping between sources for the
        # same real car, we add a per-source offset to namespace the IDs.
        VEH_ALL_OFFSET    = 0
        VEH_STATIC_OFFSET = 1_000_000
        PED_OFFSET        = 2_000_000
        sources = [
            ("tracks_world_veh_all.pkl",    ("frameid_to_box",),                                                 VEH_ALL_OFFSET),
            ("tracks_world_veh_static.pkl", ("frameid_to_propboxes", "frameid_to_rollingkde", "frameid_to_box"), VEH_STATIC_OFFSET),
            ("tracks_world_ped.pkl",        ("frameid_to_box",),                                                 PED_OFFSET),
        ]
        for fname, frame_keys, id_offset in sources:
            fpath = ps_labels_dir / fname
            if not fpath.is_file():
                continue
            try:
                tracks = pickle.load(open(fpath, "rb"))
            except Exception:
                continue
            for tid, t in tracks.items():
                if not isinstance(t, dict):
                    continue
                f2b = None
                for k in frame_keys:
                    if k in t and len(t[k]) > 0:
                        f2b = t[k]
                        break
                if f2b is not None:
                    items = f2b.items()
                else:
                    items = zip(t.get("frame_id", []), t.get("boxes", []))
                for fid, wbox in items:
                    T = fid_to_pose.get(str(fid))
                    if T is None or wbox is None or len(wbox) < 3:
                        continue
                    T_inv = np.linalg.inv(T)
                    wpt = np.array([wbox[0], wbox[1], wbox[2], 1.0], dtype=np.float64)
                    lpt = T_inv @ wpt
                    out.setdefault(str(fid), []).append((int(tid) + id_offset, (float(lpt[0]), float(lpt[1]))))
        return out

    def _make_subprocess_env(self) -> dict:
        env = os.environ.copy()
        # Drop conda activation bits from openmmlab so PYTHONPATH/PATH are sane
        # for the ms3d env's python (which we call by absolute path).
        env.pop("CONDA_PREFIX", None)
        env.pop("CONDA_DEFAULT_ENV", None)
        # Tell subprocess test.py to look at our patched python; do NOT override
        # CUDA_VISIBLE_DEVICES so they share the same GPU policy as the caller.
        # Provide their tools dir on PYTHONPATH so `import _init_path` works.
        env["PYTHONPATH"] = (
            str(self.ms3d_root / "tools") + ":" + env.get("PYTHONPATH", "")
        )
        return env
