"""Model registry: short name -> ModelSpec.

Each entry tells the mmdet3d adapter what config + weights to use, how to load
the point cloud, and which classes to keep after detection.

Adding a new model: append a new ModelSpec to MODELS. No other files change.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Optional, Tuple


@dataclass(frozen=True)
class ModelSpec:
    name: str
    description: str
    config_path: str          # relative to mmdetection3d/ root
    weights_url: str          # public download URL
    weights_filename: str     # local cached filename under weights/
    load_dim: int             # how many floats per point exist in the .bin we feed
    use_dim: int              # how many to actually pass to the model
    classes_keep: FrozenSet[str]  # post-filter; lowercased names from the model
    # Per-class score thresholds (lowercase class name -> min score). Classes not
    # listed fall back to the CLI/global --score-thr. Use this to tame noisier
    # classes without dropping the easy ones.
    score_thr_per_class: Optional[Dict[str, float]] = None
    # How many past lidar sweeps to accumulate (motion-compensated) before
    # feeding the model. 1 = current frame only; 10 matches nuScenes training.
    multi_sweep: int = 1
    # Meta-detector: aggregates predictions from `components` (list of model
    # names from this same registry) via an ensemble + temporal refinement
    # stage. config_path/weights_url are ignored when is_meta=True.
    is_meta: bool = False
    components: Tuple[str, ...] = ()
    # optional point cloud range override (for runtime config patching)
    point_cloud_range: Tuple[float, float, float, float, float, float] | None = None


# All paths assume working directory of the mmdetection3d repo root.
MODELS: Dict[str, ModelSpec] = {

    # ---- Meta-model: ensemble of cross-domain detectors (MS3D++) ----
    "ms3d_plus": ModelSpec(
        name="ms3d_plus",
        description="MS3D++ cross-domain ensemble + temporal refinement. Uses "
                    "Lyft + nuScenes pretrained detectors plus our existing "
                    "Waymo-trained PointPillars, fuses with SimpleTrack-based "
                    "temporal smoothing. Offline pipeline; predictions are "
                    "computed once per sequence at warmup.",
        config_path="",       # unused
        weights_url="",       # unused
        weights_filename="",  # unused
        load_dim=4, use_dim=4,
        classes_keep=frozenset({"car", "truck", "bus", "trailer", "construction_vehicle", "vehicle"}),
        is_meta=True,
        components=("pointpillars_waymo_d5_car",),  # we still feed our PP-Waymo's outputs
        multi_sweep=1,        # n/a for meta
    ),

    # Ablation aliases of ms3d_plus — same meta-detector, different ensemble
    # composition / weighting (see scripts/run_ensemble_experiments.py).
    "ms3d_expA": ModelSpec(
        name="ms3d_expA",
        description="MS3D++ ablation A: 7 detectors (6 VoxelRCNN + PP-Waymo), weighted Waymo=3/Lyft=2/nuScenes=1/PP=3.",
        config_path="", weights_url="", weights_filename="",
        load_dim=4, use_dim=4,
        classes_keep=frozenset({"car", "truck", "bus", "trailer", "construction_vehicle", "vehicle"}),
        is_meta=True, multi_sweep=1,
    ),
    "ms3d_expB": ModelSpec(
        name="ms3d_expB",
        description="MS3D++ ablation B: 7 detectors (6 VoxelRCNN + PP-Waymo), all equal weight.",
        config_path="", weights_url="", weights_filename="",
        load_dim=4, use_dim=4,
        classes_keep=frozenset({"car", "truck", "bus", "trailer", "construction_vehicle", "vehicle"}),
        is_meta=True, multi_sweep=1,
    ),
    "ms3d_expC": ModelSpec(
        name="ms3d_expC",
        description="MS3D++ ablation C: 6 VoxelRCNN detectors (no PP), all equal weight.",
        config_path="", weights_url="", weights_filename="",
        load_dim=4, use_dim=4,
        classes_keep=frozenset({"car", "truck", "bus", "trailer", "construction_vehicle", "vehicle"}),
        is_meta=True, multi_sweep=1,
    ),
    "ms3d_expD": ModelSpec(
        name="ms3d_expD",
        description="MS3D++ ablation D: no Waymo VoxelRCNN; PP-Waymo=3, Lyft=2, nuScenes=1.",
        config_path="", weights_url="", weights_filename="",
        load_dim=4, use_dim=4,
        classes_keep=frozenset({"car", "truck", "bus", "trailer", "construction_vehicle", "vehicle"}),
        is_meta=True, multi_sweep=1,
    ),

    # Diagnostic ensembles for the 4-video sweep (Lyft + nuScenes + one swap source).
    "ms3d_v1": ModelSpec(
        name="ms3d_v1",
        description="3-source ensemble (Lyft + nuScenes + Waymo PV-RCNN++) on Boreas frames 0-200.",
        config_path="", weights_url="", weights_filename="",
        load_dim=4, use_dim=4,
        classes_keep=frozenset({"car", "truck", "bus", "trailer", "construction_vehicle", "vehicle"}),
        is_meta=True, multi_sweep=1,
    ),
    "ms3d_v2": ModelSpec(
        name="ms3d_v2",
        description="3-source ensemble (Lyft + nuScenes + Waymo VoxelRCNN) on Boreas frames 200-400.",
        config_path="", weights_url="", weights_filename="",
        load_dim=4, use_dim=4,
        classes_keep=frozenset({"car", "truck", "bus", "trailer", "construction_vehicle", "vehicle"}),
        is_meta=True, multi_sweep=1,
    ),
    "ms3d_v3": ModelSpec(
        name="ms3d_v3",
        description="3-source ensemble (Lyft + nuScenes + Waymo PV-RCNN++) on Boreas frames 200-400.",
        config_path="", weights_url="", weights_filename="",
        load_dim=4, use_dim=4,
        classes_keep=frozenset({"car", "truck", "bus", "trailer", "construction_vehicle", "vehicle"}),
        is_meta=True, multi_sweep=1,
    ),
    "ms3d_v4": ModelSpec(
        name="ms3d_v4",
        description="3-source ensemble (Lyft + nuScenes + PointPillars-Waymo TTA) on Boreas frames 200-400.",
        config_path="", weights_url="", weights_filename="",
        load_dim=4, use_dim=4,
        classes_keep=frozenset({"car", "truck", "bus", "trailer", "construction_vehicle", "vehicle"}),
        is_meta=True, multi_sweep=1,
    ),


    # ---- 360° / full-FOV options (best fit for Boreas geometry) ----
    "centerpoint_nus": ModelSpec(
        name="centerpoint_nus",
        description="CenterPoint voxel0075 + DCN + circle-NMS, trained on nuScenes (10-class, 360°). "
                    "We keep heads 0/1/2 (vehicle classes). Per-class thresholds raised to suppress "
                    "tree/clutter FPs noticed on Boreas.",
        config_path="configs/centerpoint/centerpoint_voxel0075_second_secfpn_head-dcn-circlenms_8xb4-cyclic-20e_nus-3d.py",
        weights_url=(
            "https://download.openmmlab.com/mmdetection3d/v1.0.0_models/centerpoint/"
            "centerpoint_0075voxel_second_secfpn_dcn_circlenms_4x8_cyclic_20e_nus/"
            "centerpoint_0075voxel_second_secfpn_dcn_circlenms_4x8_cyclic_20e_nus_20220810_025930-657f67e0.pth"
        ),
        weights_filename="centerpoint_voxel0075_dcn_circlenms_nus.pth",
        load_dim=5, use_dim=5, multi_sweep=10,
        classes_keep=frozenset({"car", "truck", "bus", "trailer", "construction_vehicle"}),
        score_thr_per_class={
            "car": 0.4,
            "truck": 0.5,
            "bus": 0.5,
            "trailer": 0.6,
            "construction_vehicle": 0.6,
        },
    ),

    "centerpoint_nus_no_dcn": ModelSpec(
        name="centerpoint_nus_no_dcn",
        description="CenterPoint voxel0075 + circle-NMS (no DCN) — fallback if DCN ops aren't compiled.",
        config_path="configs/centerpoint/centerpoint_voxel0075_second_secfpn_head-circlenms_8xb4-cyclic-20e_nus-3d.py",
        weights_url=(
            "https://download.openmmlab.com/mmdetection3d/v1.0.0_models/centerpoint/"
            "centerpoint_0075voxel_second_secfpn_circlenms_4x8_cyclic_20e_nus/"
            "centerpoint_0075voxel_second_secfpn_circlenms_4x8_cyclic_20e_nus_20220810_011659-04cb3a3b.pth"
        ),
        weights_filename="centerpoint_voxel0075_circlenms_nus.pth",
        load_dim=5, use_dim=5, multi_sweep=10,
        classes_keep=frozenset({"car", "truck", "bus", "trailer", "construction_vehicle"}),
    ),

    "bevfusion_lidar_nus": ModelSpec(
        name="bevfusion_lidar_nus",
        description="BEVFusion (LiDAR-only mode) trained on nuScenes (10-class, 360°). "
                    "Voxel-0.075 + SECOND backbone + transformer head. ~69.6 mAP/64.9 NDS — "
                    "strictly stronger than CenterPoint nuScenes. Ships custom CUDA ops; "
                    "config at projects/BEVFusion/. We keep heads 0/1/2 (vehicle classes).",
        config_path="projects/BEVFusion/configs/bevfusion_lidar_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d.py",
        weights_url=(
            "https://download.openmmlab.com/mmdetection3d/v1.1.0_models/bevfusion/"
            "bevfusion_lidar_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d-2628f933.pth"
        ),
        weights_filename="bevfusion_lidar_nus_spconv2.pth",
        load_dim=5, use_dim=5, multi_sweep=10,
        classes_keep=frozenset({"car", "truck", "bus", "trailer", "construction_vehicle"}),
    ),

    "centerpoint_pillar_nus": ModelSpec(
        name="centerpoint_pillar_nus",
        description="CenterPoint pillar (0.2) on nuScenes — faster, lower quality.",
        config_path="configs/centerpoint/centerpoint_pillar02_second_secfpn_head-circlenms_8xb4-cyclic-20e_nus-3d.py",
        weights_url=(
            "https://download.openmmlab.com/mmdetection3d/v1.0.0_models/centerpoint/"
            "centerpoint_02pillar_second_secfpn_circlenms_4x8_cyclic_20e_nus/"
            "centerpoint_02pillar_second_secfpn_circlenms_4x8_cyclic_20e_nus_20220811_031844-191a3822.pth"
        ),
        weights_filename="centerpoint_pillar02_circlenms_nus.pth",
        load_dim=5, use_dim=5, multi_sweep=10,
        classes_keep=frozenset({"car", "truck", "bus", "trailer", "construction_vehicle"}),
    ),

    "pointpillars_waymo_d5_car": ModelSpec(
        name="pointpillars_waymo_d5_car",
        description="PointPillars trained on Waymo-D5, car-only. 360° / 64-beam — closest sensor "
                    "domain to Boreas in mmdet3d.",
        config_path="configs/pointpillars/pointpillars_hv_secfpn_sbn-all_16xb2-2x_waymoD5-3d-car.py",
        weights_url=(
            "https://download.openmmlab.com/mmdetection3d/v0.1.0_models/pointpillars/"
            "hv_pointpillars_secfpn_sbn_2x16_2x_waymoD5-3d-car/"
            "hv_pointpillars_secfpn_sbn_2x16_2x_waymoD5-3d-car_20200901_204315-302fc3e7.pth"
        ),
        weights_filename="pointpillars_waymoD5_car.pth",
        load_dim=6, use_dim=5,
        classes_keep=frozenset({"car"}),
    ),

    # ---- KITTI front-FOV options (will MISS rear/side cars on Boreas) ----
    "pv_rcnn_kitti": ModelSpec(
        name="pv_rcnn_kitti",
        description="PV-RCNN 3-class on KITTI. Highest KITTI Car AP in zoo (89.20 Easy) but "
                    "trained on FRONT 90° only — rear/side cars will be missed on Boreas.",
        config_path="configs/pv_rcnn/pv_rcnn_8xb2-80e_kitti-3d-3class.py",
        weights_url=(
            "https://download.openmmlab.com/mmdetection3d/v1.1.0_models/pv_rcnn/"
            "pv_rcnn_8xb2-80e_kitti-3d-3class/"
            "pv_rcnn_8xb2-80e_kitti-3d-3class_20221117_234428-b384d22f.pth"
        ),
        weights_filename="pv_rcnn_kitti_3class.pth",
        load_dim=4, use_dim=4,
        classes_keep=frozenset({"car"}),
    ),

    "parta2_kitti_car": ModelSpec(
        name="parta2_kitti_car",
        description="Part-A2 trained on KITTI car-only. Front-FOV only.",
        config_path="configs/parta2/parta2_hv_secfpn_8xb2-cyclic-80e_kitti-3d-car.py",
        weights_url=(
            "https://download.openmmlab.com/mmdetection3d/v1.0.0_models/parta2/"
            "hv_PartA2_secfpn_2x8_cyclic_80e_kitti-3d-car/"
            "hv_PartA2_secfpn_2x8_cyclic_80e_kitti-3d-car_20210831_022017-cb7ff621.pth"
        ),
        weights_filename="parta2_kitti_car.pth",
        load_dim=4, use_dim=4,
        classes_keep=frozenset({"car"}),
    ),

    "second_kitti_car": ModelSpec(
        name="second_kitti_car",
        description="SECOND trained on KITTI car-only. Front-FOV only.",
        config_path="configs/second/second_hv_secfpn_8xb6-80e_kitti-3d-car.py",
        weights_url=(
            "https://download.openmmlab.com/mmdetection3d/v1.1.0_models/second/"
            "second_hv_secfpn_8xb6-80e_kitti-3d-car/"
            "second_hv_secfpn_8xb6-80e_kitti-3d-car-75d9305e.pth"
        ),
        weights_filename="second_kitti_car.pth",
        load_dim=4, use_dim=4,
        classes_keep=frozenset({"car"}),
    ),

    "pointpillars_kitti_car": ModelSpec(
        name="pointpillars_kitti_car",
        description="PointPillars trained on KITTI car-only. Front-FOV only.",
        config_path="configs/pointpillars/pointpillars_hv_secfpn_8xb6-160e_kitti-3d-car.py",
        weights_url=(
            "https://download.openmmlab.com/mmdetection3d/v1.0.0_models/pointpillars/"
            "hv_pointpillars_secfpn_6x8_160e_kitti-3d-car/"
            "hv_pointpillars_secfpn_6x8_160e_kitti-3d-car_20220331_134606-d42d15ed.pth"
        ),
        weights_filename="pointpillars_kitti_car.pth",
        load_dim=4, use_dim=4,
        classes_keep=frozenset({"car"}),
    ),

    "3dssd_kitti_car": ModelSpec(
        name="3dssd_kitti_car",
        description="3DSSD on KITTI car-only. Front-FOV only.",
        config_path="configs/3dssd/3dssd_4xb4_kitti-3d-car.py",
        weights_url=(
            "https://download.openmmlab.com/mmdetection3d/v1.0.0_models/3dssd/"
            "3dssd_4x4_kitti-3d-car/"
            "3dssd_4x4_kitti-3d-car_20210818_203828-b89c8fc4.pth"
        ),
        weights_filename="3dssd_kitti_car.pth",
        load_dim=4, use_dim=4,
        classes_keep=frozenset({"car"}),
    ),

    "point_rcnn_kitti": ModelSpec(
        name="point_rcnn_kitti",
        description="Point-RCNN on KITTI 3-class. Strong KITTI Car AP. Front-FOV only.",
        config_path="configs/point_rcnn/point-rcnn_8xb2_kitti-3d-3class.py",
        weights_url=(
            "https://download.openmmlab.com/mmdetection3d/v1.0.0_models/point_rcnn/"
            "point_rcnn_2x8_kitti-3d-3classes_20211208_151344.pth"
        ),
        weights_filename="point_rcnn_kitti_3class.pth",
        load_dim=4, use_dim=4,
        classes_keep=frozenset({"car"}),
    ),
}


def list_models() -> str:
    """Return a formatted listing for --list-models."""
    rows = ["Available models:\n"]
    width = max(len(n) for n in MODELS)
    for name, spec in MODELS.items():
        rows.append(f"  {name:<{width}}  {spec.description}")
    return "\n".join(rows)


def get(name: str) -> ModelSpec:
    if name not in MODELS:
        raise KeyError(f"Unknown model '{name}'. Known: {list(MODELS)}")
    return MODELS[name]
