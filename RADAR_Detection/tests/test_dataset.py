"""Step 4 gate: Dataset yields valid samples and they survive batching."""
import os
import torch
import pytest
from torch.utils.data import DataLoader

from radar_det.data.bev import BevGrid
from radar_det.data.radar import RadarClip
from radar_det.data.labels import RadarLabeler
from radar_det.data.dataset import RadarDetDataset, collate
from lidar_gt.boxes import Boxes

ROOT = "/raid/exi"
SEQ = "boreas-2024-12-04-11-45"
PS = "/raid/exi/ms3d_workdir/boreas_route_full/tuning/baseline_36view/ps_ensemble_b/final_ps_dict.pkl"

pytestmark = pytest.mark.skipif(
    not (os.path.isdir(f"{ROOT}/{SEQ}/radar") and os.path.isfile(PS)),
    reason="Boreas data or MS3D pseudo-GT not present",
)


@pytest.fixture(scope="module")
def ds():
    grid = BevGrid()
    clip = RadarClip(ROOT, SEQ, grid)
    lab = RadarLabeler(PS, clip)
    return RadarDetDataset([(clip, lab)])


def test_dataset_nonempty_and_sample_shape(ds):
    assert len(ds) > 0
    s = ds[len(ds) // 2]
    assert s["image"].shape == (1, 1024, 1024) and s["image"].dtype == torch.float32
    assert isinstance(s["boxes"], Boxes)
    assert len(s["boxes"]) == len(s["ignore"])


def test_collate_batches(ds):
    loader = DataLoader(ds, batch_size=3, collate_fn=collate, num_workers=0)
    batch = next(iter(loader))
    assert batch["image"].shape == (3, 1, 1024, 1024)
    assert len(batch["boxes"]) == 3 and isinstance(batch["boxes"][0], Boxes)
    assert len(batch["ignore"]) == 3 and len(batch["frame_id"]) == 3
