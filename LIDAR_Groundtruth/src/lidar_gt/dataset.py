"""Stage 1 — materialize a Boreas clip as an MS3D ``CustomDataset``.

MS3D's domain-adaptation loader reads one ``sequences/<seq>/<seq>.pkl`` plus raw
``lidar/<fid>.npy`` sweeps and an ``ImageSets/<split>.txt`` listing the sequence
(the ``custom_infos_*.pkl`` / INFO_PATH fields are vestigial for this loader). We
write that layout to a /raid workdir (data only), symlink it under ``MS3D/data``
so the relative ``../data/<seq>`` DATA_PATH resolves, and generate the dataset
config the fusion stage points at — all without editing MS3D source.

Pose convention note: MS3D expects the rotation block of each 4x4 pose
TRANSPOSED relative to ``BoreasData.pose`` (translation kept). This matches the
validated boreas_skyway_ft format exactly.
"""
from __future__ import annotations
import os
import pickle
from pathlib import Path
import numpy as np

from .data import BoreasData
from .util.config import PipelineCfg
from .util.transforms import rot_z

# Dataset config template (mirrors MS3D's custom_dataset_da.yaml). Only DATA_PATH
# and the split/info names vary per run, so we generate it rather than patch it.
_DATASET_CFG = """\
DATASET: 'CustomDataset'
DATA_PATH: '{data_path}'
SHIFT_COOR: [0.0, 0.0, {shift_coor}]
POINT_CLOUD_RANGE: [-75.2, -75.2, -2, 75.2, 75.2, 4]
MAX_SWEEPS: 4
DATA_SPLIT: {{'train': train, 'test': test}}
SAMPLED_INTERVAL: {{'train': 1, 'test': 1}}
INFO_PATH: {{'train': [custom_infos_train.pkl], 'test': [custom_infos_test.pkl]}}
POINT_FEATURE_ENCODING: {{
    encoding_type: absolute_coordinates_encoding,
    used_feature_list: ['x', 'y', 'z', 'timestamp'],
    src_feature_list: ['x', 'y', 'z', 'timestamp'],
}}
CLASS_NAMES: ['Vehicle', 'Pedestrian', 'Cyclist']
CLASS_MAPPING: {{'car': 'Vehicle', 'truck': 'Vehicle', 'bus': 'Vehicle', 'Vehicle': 'Vehicle',
                'motorcycle': 'Cyclist', 'bicycle': 'Cyclist', 'Cyclist': 'Cyclist',
                'pedestrian': 'Pedestrian', 'Pedestrian': 'Pedestrian'}}
DATA_AUGMENTOR:
    DISABLE_AUG_LIST: ['placeholder']
    AUG_CONFIG_LIST:
        - NAME: random_world_flip
          ALONG_AXIS_LIST: ['x', 'y']
        - NAME: random_world_rotation
          WORLD_ROT_ANGLE: [-0.78539816, 0.78539816]
        - NAME: random_world_scaling
          WORLD_SCALE_RANGE: [0.95, 1.05]
DATA_PROCESSOR:
    - NAME: mask_points_and_boxes_outside_range
      REMOVE_OUTSIDE_BOXES: True
    - NAME: shuffle_points
      SHUFFLE_ENABLED: {{'train': True, 'test': False}}
    - NAME: transform_points_to_voxels
      VOXEL_SIZE: [0.1, 0.1, 0.15]
      MAX_POINTS_PER_VOXEL: 5
      MAX_NUMBER_OF_VOXELS: {{'train': 80000, 'test': 90000}}
"""


def build_dataset(cfg: PipelineCfg) -> str:
    """Write the MS3D CustomDataset for cfg.data.sequence. Returns the workdir."""
    wd, seq = cfg.dataset.workdir, cfg.dataset.seq_name
    data = BoreasData(cfg.data.root, cfg.data.sequence, deskew=cfg.data.deskew)
    fids = data.frame_ids()
    if cfg.data.frame_range:
        fids = fids[cfg.data.frame_range[0]:cfg.data.frame_range[1]]

    lidar_dir = Path(wd) / "sequences" / seq / "lidar"
    lidar_dir.mkdir(parents=True, exist_ok=True)
    (Path(wd) / "ImageSets").mkdir(parents=True, exist_ok=True)

    # vehicle-align: rotate every sweep +deg CCW about z AND conjugate each pose by
    # the same rotation, so MS3D's 4-sweep accumulation stays exact in the rotated
    # frame (proven: rotated_accum == R @ unrotated_accum). Detection/fusion then
    # run vehicle-aligned; final_ps comes out in this frame.
    R4 = rot_z(cfg.data.rotate_deg).astype(np.float32) if cfg.data.rotate_deg else None

    infos, poses = [], []
    for i, fid in enumerate(fids):
        pts = data.points(fid)[:, :3].astype(np.float32)
        if R4 is not None:
            pts = pts @ R4[:3, :3].T              # p' = R @ p
        lp = str(lidar_dir / f"{fid}.npy")
        np.save(lp, pts)
        p = data.pose(fid).astype(np.float32)
        bp = p.copy()
        bp[:3, :3] = p[:3, :3].T                  # MS3D transposes the rotation block
        if R4 is not None:
            bp = R4 @ bp @ R4.T                   # conjugate (R4^-1 == R4.T): keeps accumulation consistent
        poses.append(bp)
        infos.append({"frame_id": str(fid), "timestamp": int(fid),
                      "point_cloud": {"lidar_sequence": seq, "sample_idx": i, "num_features": 3},
                      "lidar_path": lp, "pose": bp,
                      "annos": {"name": np.array([], dtype=object),
                                "gt_boxes_lidar": np.zeros((0, 7), dtype=np.float32)}})
        if i % 500 == 0:
            print(f"[build] {i}/{len(fids)}", flush=True)

    np.save(str(lidar_dir.parent / "lidar_odom.npy"), np.stack(poses).astype(np.float32))
    pickle.dump(infos, open(lidar_dir.parent / f"{seq}.pkl", "wb"))
    for split in ("train", "test"):
        (Path(wd) / "ImageSets" / f"{split}.txt").write_text(seq + "\n")
    link_into_ms3d(cfg)
    print(f"[build] done: {len(fids)} frames -> {wd}", flush=True)
    return wd


def link_into_ms3d(cfg: PipelineCfg) -> str:
    """Symlink the workdir under MS3D/data/<seq_name> so ``../data/<seq_name>``
    resolves when MS3D tools run with cwd=tools. Returns the relative DATA_PATH."""
    link = Path(cfg.ms3d.root) / "data" / cfg.dataset.seq_name
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        if link.is_symlink():
            link.unlink()
        else:
            return f"../data/{cfg.dataset.seq_name}"
    os.symlink(Path(cfg.dataset.workdir).resolve(), link)
    return f"../data/{cfg.dataset.seq_name}"


def write_dataset_config(cfg: PipelineCfg, out_dir: str) -> str:
    """Generate the MS3D dataset config the fusion stage references. Returns its
    absolute path. DATA_PATH stays relative to MS3D/tools (resolved via the
    symlink) so the file itself can live in the scratch run dir."""
    shift = cfg.fusion.get("shift_coor", 2.05)
    txt = _DATASET_CFG.format(data_path=f"../data/{cfg.dataset.seq_name}", shift_coor=shift)
    out = Path(out_dir) / f"custom_dataset_da_{cfg.dataset.seq_name}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(txt)
    return str(out.resolve())
