# DetZero on Boreas — Handoff Doc

You're picking up an effort to integrate **DetZero** (PJLab-ADG, ICCV 2023, https://github.com/PJLab-ADG/DetZero) as a new detector in an existing Boreas 3D-detection visualization pipeline. This doc gives you everything needed to do that without seeing the prior conversation. Read top-to-bottom once before starting.

## What we're trying to do

Run multi-vehicle 3D detection on the **Boreas autonomous-driving dataset** (Toronto/UTIAS) and produce per-sequence MP4 videos with projected boxes on the front-camera image alongside a BEV plot. We have a working pipeline using several baseline detectors from `mmdetection3d`. The user (UTIAS researcher) wants to add DetZero because of its strong Waymo numbers (85.15 mAPH L2) and its long-term temporal refinement stage that none of the other detectors provide.

**This is non-commercial academic research.** That matters because DetZero's weights are under Waymo's license — non-commercial use is fine, redistribution is not.

## Repo layout

```
/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/
├── mmdetection3d/                # vendored 3rd-party. DO NOT MODIFY.
├── weights/                      # local weights cache. .gitignored.
├── docs/                         # docs incl this file
└── src/                          # our package
    ├── pyproject.toml
    ├── lidar_gt/                 # importable as `lidar_gt`
    │   ├── calib/boreas.py       # parses Boreas calib (intrinsics + extrinsics)
    │   ├── datasets/boreas.py    # iterates sequences, multi-sweep loader
    │   ├── detectors/
    │   │   ├── base.py           # Detector ABC + Detections dataclass
    │   │   ├── registry.py       # ModelSpec entries — ADD detzero entry here
    │   │   └── mmdet3d_lidar.py  # adapter for mmdet3d models
    │   ├── tracking/             # scaffold (IdentityTracker only for now)
    │   ├── viz/                  # bev/projection/compose
    │   ├── io/preds.py           # JSON schema for predictions
    │   └── pipeline/run.py       # stage_detect / stage_render / stage_video
    └── scripts/
        └── boreas_run.py         # CLI entry point
```

The environment is `conda activate openmmlab` (Python 3.8, PyTorch from openmmlab pin). DetZero requires a **different conda env** because of dependency conflicts — see below.

## How to run the existing pipeline (for context)

```bash
conda activate openmmlab
cd /home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/src

# list models
python scripts/boreas_run.py --list-models

# run a model on 200 frames of one sequence
python scripts/boreas_run.py \
    --seq /raid/exi/boreas-2024-12-04-11-45 \
    --model centerpoint_nus \
    --stage all --max-frames 200
```

Outputs land in `/raid/exi/<seq>/eric_viz_out/<model_name>/{preds,proj,bev,combined,video.mp4}`.

Stages: `detect` writes per-frame JSONs in `preds/`. `render` reads JSONs and writes PNG/JPG frames. `video` stitches with ffmpeg. `all` = all three. Re-runnable; `detect` skips frames whose JSON already exists.

## The integration target

Add `"detzero"` (or similar) to the model registry. After your work, this should run:

```bash
python scripts/boreas_run.py \
    --seq /raid/exi/boreas-2024-12-04-11-45 \
    --model detzero \
    --stage all --max-frames 200
```

and produce predictions in the same JSON schema as other models (so the existing renderer Just Works).

## The Detector interface

Defined in `src/lidar_gt/detectors/base.py`:

```python
@dataclass
class Detections:
    bboxes_3d: np.ndarray    # (N, 7) [x, y, z, dx, dy, dz, yaw] in lidar frame
    scores: np.ndarray       # (N,)
    labels: np.ndarray       # (N,) int class ids
    label_names: Optional[List[str]] = None  # lowercased names ('car', 'truck', ...)

class Detector:
    name: str = "abstract"
    def __call__(self, points_path=None, points=None) -> Detections: ...
```

You implement a `DetZeroDetector(Detector)` in a new file `src/lidar_gt/detectors/detzero.py` (or whatever name). It must return `Detections` in the **current lidar frame** (x-forward, y-left, z-up).

## The registry entry

Defined in `src/lidar_gt/detectors/registry.py`. Existing entries look like:

```python
@dataclass(frozen=True)
class ModelSpec:
    name: str
    description: str
    config_path: str         # path under mmdet3d/ — irrelevant for you
    weights_url: str         # public URL OR Drive folder
    weights_filename: str
    load_dim: int            # how many floats per point in the .bin
    use_dim: int
    classes_keep: FrozenSet[str]
    score_thr_per_class: Optional[Dict[str, float]] = None
    multi_sweep: int = 1
    point_cloud_range: Tuple[...] | None = None

MODELS["detzero"] = ModelSpec(
    name="detzero",
    description="DetZero offline detection + tracking + refinement, Waymo-trained...",
    config_path="",           # not used; you'll have your own
    weights_url="https://drive.google.com/drive/folders/1SUzMox9oNte_DYkeceERDSNMWvKKUeGn",
    weights_filename="detzero_weights",
    load_dim=6, use_dim=5,    # Waymo format; you'll do what's needed
    classes_keep=frozenset({"car", "truck", "bus", "trailer", "construction_vehicle"}),
    multi_sweep=4,            # DetZero uses 4-sweep CenterPoint for DET
)
```

The `MMDet3DLidarDetector` class won't work for DetZero (different framework). You'll need a custom Detector subclass that orchestrates DetZero's pipeline. See **Integration approach** below.

## DetZero in 1 minute

3-stage pipeline:

1. **DET** — multi-sweep CenterPoint trained on Waymo. Per-frame detection. They ship 4-sweep variants. This is the only stage trained on Waymo Vehicle/Pedestrian/Cyclist; equivalent in quality to a 4-sweep CenterPoint-Waymo we don't have weights for elsewhere.
2. **TRK** — offline tracker that builds complete tracklets across the **entire sequence**. They use motion-prediction + association with full future visibility (unlike causal trackers). Gives stable track IDs.
3. **REF** — three learned NN modules running on each tracklet:
   - **GRM** (Geometry Refining Model): refines `(dx, dy, dz)` using all points across the track
   - **PRM** (Position Refining Model): refines `(x, y, z, yaw)` using temporal context
   - **CRM** (Confidence Refining Model): re-scores using full track features
   The published +12 mAPH gain over baseline CenterPoint comes mostly from REF.

**Critical**: REF is offline — needs the FULL sequence's tracklets at once. Cannot stream frame-by-frame.

Repo structure (after clone):

```
DetZero/
├── detection/     # stage 1 — wraps OpenPCDet's CenterPoint
├── tracking/      # stage 2
├── refining/      # stage 3 (geometry, position, confidence sub-models)
└── utils/         # shared utilities
```

Their docs: `DetZero/docs/INSTALL.md`, `DetZero/detection/README.md`, etc. Read those carefully — they're the source of truth.

## DetZero installation (separate conda env)

Their requirements conflict with the current `openmmlab` env (PyTorch version, spconv version). Use a **separate env**:

```bash
conda create -n detzero python=3.8 -y
conda activate detzero
# Per their INSTALL.md (verify exact versions on their repo):
# - PyTorch 1.10.0 + CUDA 11.1
# - spconv-cu111 v2.x
# - waymo-open-dataset-tf-2-5-0 (pulls TF 2.5)
# - OpenPCDet (clone alongside DetZero or pip install -e .)
# - Their custom CUDA ops in 4 places (utils, detection, tracking, refining)
```

**CUDA op compilation** is the most likely failure point. The host has CUDA 11.x available at `/usr/local/cuda/`. If they fail, common fixes are CUDA arch flags (system has compute_70/75/80/86 from a previous BEVFusion build). The Python's torch and the env's nvcc must match major CUDA versions.

**Weights download**: from their Drive folder `https://drive.google.com/drive/folders/1SUzMox9oNte_DYkeceERDSNMWvKKUeGn`. Currently no auto-download — manual via `gdown` or browser. Land them in `/home/exi/Desktop/Eric_X_UTIAS_2026/LIDAR_Groundtruth/weights/detzero/{det,trk,grm,prm,crm}.pth` (organize as you see fit). License: Waymo non-commercial only. Don't redistribute.

## The Boreas dataset

Three sequences on local disk:

```
/raid/exi/boreas-2024-12-04-11-45/
├── lidar/<microseconds>.bin   # ~5600 frames @ 10 Hz, Velodyne Alpha Prime (VLS-128)
├── camera/<microseconds>.png  # forward-only mono camera @ 2448x2048
├── applanix/lidar_poses.csv   # pose per lidar timestamp — KEY for ego motion comp
├── calib/                     # intrinsics + extrinsics
├── radar/                     # not needed
├── aeva/                      # alternate lidar, not needed
└── ...
/raid/exi/boreas-2024-12-04-14-28/
/raid/exi/boreas-2024-12-23-16-27/
```

### LiDAR .bin format

**6 floats per point**: `(x, y, z, intensity[0-255], ring[0-127], time[s])`. ~218K points/scan, range up to ~200m, 360° FOV, 10 Hz. Lidar frame is **x-forward, y-left, z-up**.

To load: `np.fromfile(path, dtype=np.float32).reshape(-1, 6)`. See `src/lidar_gt/datasets/boreas.py::load_boreas_points`.

For Waymo input (DetZero needs this): Waymo expects `(x, y, z, intensity, elongation, NLZ_flag)` — 6 floats. We **zero-pad elongation and NLZ_flag** (Boreas doesn't measure them). The detector handles graceful degradation; we've verified this works with PointPillars-Waymo in the existing pipeline.

### applanix/lidar_poses.csv

Columns: `GPSTime, easting, northing, altitude, vel_east, vel_north, vel_up, roll, pitch, heading, angvel_z, angvel_y, angvel_x`.

- `GPSTime` is microseconds and **matches the .bin filenames exactly** (per-lidar-frame ego pose).
- Position: UTM `(easting, northing, altitude)` in meters. ENU world frame (X=east, Y=north, Z=up).
- Orientation: `(roll, pitch, heading)` in **radians**, **NED convention** (heading clockwise from North).

**Critical bug we already fixed**: heading is NED. World frame is ENU. To convert: `yaw_ENU = π/2 - heading`. Also flip signs on roll and pitch when going NED→ENU. See `src/lidar_gt/datasets/boreas.py::_euler_zyx_to_R` for the working implementation.

**Sanity check**: when the ego moves forward, the local-frame delta over N frames should be predominantly `+x`. We verified this works for frames 100, 200, 500, 1000.

### Calibration

`calib/T_camera_lidar.txt` — 4x4 lidar→camera extrinsic.
`calib/camera0_intrinsics.yaml` — pinhole + radial distortion.
`calib/T_applanix_lidar.txt` — 4x4 IMU→lidar (likely the column-major form, see Boreas docs to confirm convention).

For DetZero, you probably don't need the camera calib. You only need: per-frame point clouds + per-frame ego poses + class names.

## Integration approach (recommended)

DetZero's REF stage requires the **whole sequence's tracklets** before it can refine anything. So the integration is not "drop in a Detector that runs per-frame". The shape is:

```
Phase A (one-time per sequence):
  1. Boreas → Waymo-info adapter writes a fake "Waymo dataset" pointing at Boreas point clouds.
  2. Run DetZero DET on all frames → per-frame detection .pkl.
  3. Run DetZero TRK on the detection .pkl → tracklet .pkl.
  4. Run DetZero REF (GRM → PRM → CRM) on tracklets → refined boxes per frame.
  5. Read refined boxes back as our per-frame Detections JSON.

Phase B (our existing pipeline):
  stage_render reads the JSONs and renders proj/BEV/combined as usual.
  stage_video stitches.
```

So implement `DetZeroDetector` as a class that, on **first call** (or via a separate "warmup" method), runs Phase A for the whole sequence, then per-frame `__call__` just returns cached results.

### Boreas → Waymo info.pkl adapter (the bulk of the work)

DetZero's data loader is OpenPCDet's `WaymoDataset` class, modified. It expects:

1. **A directory of `.npy` point cloud files** named by Waymo's frame-id convention (`<sequence_name>_<frame_idx>.npy`), each file containing `(N, num_features)` float32 array. Features typically: `(x, y, z, intensity, elongation, NLZ, return_idx?)` — check their exact expected shape per laser.

2. **An `info.pkl` file**: a list of dicts, one per frame. Each dict roughly:
   ```python
   {
       "point_cloud": {"num_features": 6, "lidar_sequence": "boreas-2024-12-04-11-45",
                       "sample_idx": 0, "timestamp": 1733330730809936},
       "frame_id": "boreas-2024-12-04-11-45_000_0000",
       "metadata": {"context_name": "...", "timestamp_micros": 1733330730809936},
       "pose": <4x4 numpy array: T_world_lidar>,
       "annos": None,  # we don't have labels; OK for inference
       ...
   }
   ```
   (Exact schema: read `DetZero/detection/pcdet/datasets/waymo/waymo_dataset.py` or whatever they have. Match it precisely.)

3. **A multi-sweep info**: their 4-sweep DET wants sweep info embedded — likely a list of sweep dicts under `sweeps:` key with per-sweep timestamp + relative pose + path.

The `pose` field must be `T_world_lidar` (4x4). Build it from `applanix/lidar_poses.csv`:

```python
def build_T_world_lidar(row):
    # row is a dict from lidar_poses.csv
    yaw = np.pi/2 - row['heading']  # NED -> ENU
    R = Rz(yaw) @ Ry(-row['pitch']) @ Rx(-row['roll'])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [row['easting'], row['northing'], row['altitude']]
    return T
```

(Code already exists in `src/lidar_gt/datasets/boreas.py::_euler_zyx_to_R` and `BoreasSequence._load_lidar_poses`. Reuse it.)

For the **per-frame .npy point cloud files**, reformat Boreas 6-feat to Waymo 6-feat:

```python
def boreas_to_waymo_pcd(bin_path: Path) -> np.ndarray:
    pts = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 6)
    xyz = pts[:, :3]
    intensity = (pts[:, 3:4] / 255.0).astype(np.float32)  # normalize
    elongation = np.zeros((pts.shape[0], 1), dtype=np.float32)
    nlz = np.zeros((pts.shape[0], 1), dtype=np.float32)
    return np.concatenate([xyz, intensity, elongation, nlz], axis=1)  # (N, 6)
```

### Wiring it into our CLI

`src/scripts/boreas_run.py` currently dispatches to `MMDet3DLidarDetector` for everything. You can either:

- **(a) Subclass cleanly**: write `DetZeroDetector(Detector)` and dispatch on `spec.name` in `run_pipeline`. Cleanest.
- **(b) Add a `--use-detzero` flag**: bypass the registry path entirely. Hackier.

Prefer (a). The pipeline currently does:

```python
from lidar_gt.detectors.mmdet3d_lidar import MMDet3DLidarDetector
detector = MMDet3DLidarDetector(model_name=model_name, ...)
```

Change to dispatch by name:

```python
spec = registry_get(model_name)
if spec.name == "detzero":
    from lidar_gt.detectors.detzero import DetZeroDetector
    detector = DetZeroDetector(seq_root, weights_dir=..., detzero_repo=...)
    detector.warmup_run_phase_a(sequence)   # runs DET+TRK+REF for whole seq
else:
    detector = MMDet3DLidarDetector(model_name=model_name, ...)
```

Then `stage_detect` calls `detector(frame.lidar_path)` per frame, which for DetZero just returns the cached refined results.

### The cached-results approach

Recommended flow for `DetZeroDetector`:

```python
class DetZeroDetector(Detector):
    name = "detzero"

    def __init__(self, seq_root, weights_dir, detzero_repo, ..., env_python="/path/to/detzero/python"):
        self.seq_root = Path(seq_root)
        self.cache = {}  # frame_id -> Detections
        self._ran = False
        # Don't run anything heavy here.

    def warmup(self, sequence: BoreasSequence):
        """Build Boreas->Waymo info, run DetZero pipeline, parse results into self.cache."""
        if self._ran: return
        # 1. Convert Boreas to Waymo format (write npy + info.pkl in a temp/cache dir)
        # 2. Subprocess: activate detzero conda env, run DET, TRK, REF
        # 3. Parse final refined predictions; populate self.cache keyed by frame_id (ts_us string)
        self._ran = True

    def __call__(self, points_path=None, points=None) -> Detections:
        if not self._ran:
            raise RuntimeError("Call warmup(sequence) before per-frame inference")
        frame_id = Path(points_path).stem
        return self.cache.get(frame_id, Detections(np.zeros((0,7)), np.zeros(0), np.zeros(0, dtype=np.int64), []))
```

Running DetZero subprocesses from our env: their Python is at a different location than `openmmlab`'s. Just exec their `python` directly:

```python
subprocess.run(["/home/exi/miniconda3/envs/detzero/bin/python", "DetZero/detection/run.py", ...], check=True)
```

The pipeline driver should call `detector.warmup(seq)` once before iterating frames. Add a hook in `pipeline/run.py::stage_detect`:

```python
def stage_detect(sequence, detector, out_root, ...):
    if hasattr(detector, "warmup"):
        detector.warmup(sequence)
    for i in tqdm(...):
        det = detector(points_path=frame.lidar_path)
        # ... rest unchanged
```

This way both single-frame and offline detectors share the same loop.

## Coordinate conventions checklist

Everything in our pipeline is **lidar-frame x-forward, y-left, z-up**. DetZero's published configs use Waymo's coordinate system, which is also x-forward, y-left, z-up — **same convention**, no per-point rotation needed. Just feed the points as-is.

The only convention question is the ego pose `T_world_lidar`. DetZero wants 4x4 SE(3) in ENU world with body x-forward. Our code already produces that.

## Validation steps once it runs

1. **Frame 0 of seq 1**: should produce some detections (parked-car row visible to the left-rear of ego at frame 0). Compare to other models' frame 0 output JSON at `/raid/exi/boreas-2024-12-04-11-45/eric_viz_out/centerpoint_nus/preds/1733330730809936.json`.
2. **U-turn frame**: somewhere in the middle of the sequence the ego does a U-turn. Other detectors (PointPillars-Waymo) showed orientation jitter — DetZero's REF should smooth this out. Visual check on the combined video.
3. **Far-range detection**: DetZero claims good far-range performance. Look for boxes beyond 50m that other detectors miss.
4. **Empty frames**: should be very few (≤ a handful). Many empties = something broken in the adapter (probably the pose direction or feature ordering).

## What NOT to do

- **Don't modify `mmdetection3d/`.** It's vendored. If you need any utility from it, copy into our codebase.
- **Don't try to share a conda env.** DetZero's PyTorch 1.10 + spconv-cu111 conflicts with openmmlab's stack. Two envs is correct.
- **Don't redistribute weights.** Waymo non-commercial license. Local use only.
- **Don't change the JSON schema in `io/preds.py`.** The renderer depends on it.
- **Don't run DetZero on the GPU at the same time as another model.** Single H100/A100 GPU on this box; serialize.

## What you'll probably get stuck on

In rough order of likelihood:

1. **CUDA op compilation in DetZero's `utils/`/`detection/`/`tracking/`/`refining/`.** Mismatched torch/CUDA. Read each module's setup.py for arch flags. The host has CUDA 11.x at `/usr/local/cuda/`.
2. **The exact schema of their `info.pkl`.** Read their `waymo_dataset.py` line-by-line; don't guess. Build the dict to match, even keys you think aren't needed.
3. **Their tracking stage expects per-frame ego pose + per-frame timestamp.** Make sure your info.pkl has both, and they match the frame ordering.
4. **Memory.** Full-sequence refinement on 5600 frames may run out of RAM if they load everything at once. They have a sliding-window option somewhere — find it.
5. **Class name mapping.** Waymo classes are `Vehicle`, `Pedestrian`, `Cyclist` (capitalized, English). Our `Detections.label_names` are lowercase (`car`, etc.). When you parse their output, map `Vehicle` → `car`. Filter out pedestrians/cyclists if user only wants vehicles (current default in `registry.py`).

## Where to ask if stuck

If something in the existing pipeline isn't clear:

- `src/lidar_gt/datasets/boreas.py` — Boreas data loading, pose math, multi-sweep accumulation
- `src/lidar_gt/detectors/base.py` — the `Detector` ABC and `Detections` schema you must produce
- `src/lidar_gt/detectors/registry.py` — model registration pattern
- `src/lidar_gt/pipeline/run.py` — how `stage_detect` orchestrates detection
- `src/scripts/boreas_run.py` — CLI entry

The user is the one who'll run this. Hand them a working `python scripts/boreas_run.py --seq /raid/exi/boreas-2024-12-04-11-45 --model detzero --stage all --max-frames 200` when you're done. They'll review the combined video and judge.

Good luck.
