"""Step 2 gate: RadarClip renders a real radar frame to a valid BEV image + pose.

Integration test against on-disk Boreas data; skipped where that data is absent.
"""
import os
import numpy as np
import pytest

from radar_det.data.bev import BevGrid
from radar_det.data.radar import RadarClip

ROOT = "/raid/exi"
SEQ = "boreas-2024-12-04-11-45"  # "fullroute"

pytestmark = pytest.mark.skipif(
    not os.path.isdir(f"{ROOT}/{SEQ}/radar"), reason="Boreas radar data not present"
)


def test_radarclip_bev_image_and_pose():
    grid = BevGrid()  # production grid: +/-75.2 m, 1024 px
    clip = RadarClip(ROOT, SEQ, grid)
    assert len(clip) > 0
    assert clip.T_radar_lidar.shape == (4, 4)

    fid = clip.frame_ids()[len(clip) // 2]
    img = clip.bev_image(fid)
    assert img.shape == (grid.size, grid.size) and img.dtype == np.float32
    assert 0.0 <= img.min() and img.max() <= 1.0
    assert img.mean() > 0.01  # non-trivial radar signal

    P = clip.pose(fid)
    assert P.shape == (4, 4)
    assert np.isclose(np.linalg.det(P[:3, :3]), 1.0, atol=1e-3)
