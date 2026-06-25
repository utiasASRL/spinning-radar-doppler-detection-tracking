"""Step 3 gate: lidar-frame GT syncs into radar frames correctly.

Integration test against on-disk Boreas data + MS3D pseudo-GT; skipped if absent.
"""
import os
import numpy as np
import pytest

from radar_det.data.bev import BevGrid
from radar_det.data.radar import RadarClip
from radar_det.data.labels import RadarLabeler

ROOT = "/raid/exi"
SEQ = "boreas-2024-12-04-11-45"
PS = "/raid/exi/ms3d_workdir/boreas_route_full/tuning/baseline_36view/ps_ensemble_b/final_ps_dict.pkl"

pytestmark = pytest.mark.skipif(
    not (os.path.isdir(f"{ROOT}/{SEQ}/radar") and os.path.isfile(PS)),
    reason="Boreas data or MS3D pseudo-GT not present",
)


@pytest.fixture(scope="module")
def lab():
    grid = BevGrid()  # production grid: +/-75.2 m, 1024 px
    clip = RadarClip(ROOT, SEQ, grid)
    return RadarLabeler(PS, clip)


def test_gt_keyed_by_lidar_frames(lab):
    assert lab._gt_ts.size > 0
    for t in lab._gt_ts[:50]:
        assert lab._nearest(lab._lidar_ts, int(t))[1] == 0  # exact lidar timestamps


def test_boxes_in_radar_frame_cropped(lab):
    clip = lab.clip
    fid = clip.frame_ids()[len(clip) // 2]
    boxes, ignore = lab.boxes_for_radar(fid)
    assert len(boxes) == len(ignore)
    if len(boxes):
        r = clip.grid.range_m + 1e-6
        assert np.all(np.abs(boxes.boxes[:, 0]) <= r)
        assert np.all(np.abs(boxes.boxes[:, 1]) <= r)


def test_pose_composition_matches_extrinsic_rotation(lab):
    clip = lab.clip
    fid = clip.frame_ids()[len(clip) // 2]
    t_l, _ = lab._nearest(lab._gt_ts, int(fid))
    T = np.linalg.inv(clip.pose(fid)) @ lab._T_world_lidar(t_l)
    E = clip.T_radar_lidar
    drot = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3].T @ E[:3, :3]) - 1) / 2, -1, 1)))
    assert drot < 1.0  # only ego rotation over the small radar<->lidar dt


def test_some_frames_have_positive_boxes(lab):
    clip = lab.clip
    assert any((~lab.boxes_for_radar(f)[1]).sum() > 0 for f in clip.frame_ids()[::100])
