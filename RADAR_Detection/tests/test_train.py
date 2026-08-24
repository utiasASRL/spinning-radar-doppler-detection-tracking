"""Step 6 gate: the Trainer runs an epoch, logs train/val loss, and checkpoints."""
import numpy as np
import torch
from torch.utils.data import Dataset

from radar_det.data.bev import BevGrid
from radar_det.models.resnet_centernet import ResNetCenterNet
from radar_det.train.trainer import Trainer
from lidar_gt.boxes import Boxes

_GT = np.array([[10.0, 5.0, 0, 4.6, 2.0, 1.7, 0.3],
                [-15.0, 8.0, 0, 5.0, 2.2, 1.7, -1.0]])


class _Fake(Dataset):
    def __init__(self, n, size):
        self.items = [{"image": torch.randn(1, size, size), "boxes": Boxes(_GT),
                       "ignore": np.zeros(2, bool), "frame_id": str(i), "clip": 0}
                      for i in range(n)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def test_trainer_runs_and_checkpoints(tmp_path):
    grid = BevGrid(range_m=75.2, size=64)
    model = ResNetCenterNet(grid=grid, pretrained=False)
    t = Trainer(model, _Fake(4, 64), _Fake(2, 64), epochs=1, batch_size=2,
                device="cpu", amp=False, ckpt_dir=tmp_path, log_every=0)
    hist = t.train()

    assert len(hist["train"]) == 1 and np.isfinite(hist["train"][0])
    assert hist["val"][0] is not None and np.isfinite(hist["val"][0])
    assert (tmp_path / "last.pt").exists()

    # load round-trips parameters into a fresh model
    model2 = ResNetCenterNet(grid=grid, pretrained=False)
    Trainer(model2, _Fake(1, 64), device="cpu", amp=False).load(tmp_path / "last.pt")
    assert torch.allclose(next(model.parameters()).detach(), next(model2.parameters()).detach())


def _ddp_worker(rank, world, ckpt_dir):
    import os
    import torch.distributed as dist
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank),
                      MASTER_ADDR="127.0.0.1", MASTER_PORT="29517")
    grid = BevGrid(range_m=75.2, size=64)
    model = ResNetCenterNet(grid=grid, pretrained=False)
    hist = Trainer(model, _Fake(8, 64), _Fake(2, 64), epochs=1, batch_size=2,
                   device="cpu", amp=False, ckpt_dir=ckpt_dir, log_every=0).train()
    assert len(hist["train"]) == 1 and np.isfinite(hist["train"][0])
    dist.destroy_process_group()


def test_trainer_ddp_gloo(tmp_path):
    torch.multiprocessing.spawn(_ddp_worker, args=(2, str(tmp_path)), nprocs=2, join=True)
    ckpt = torch.load(tmp_path / "last.pt", map_location="cpu")  # rank 0 wrote raw module keys
    assert len(ckpt["history"]["train"]) == 1
    assert not any(k.startswith("module.") for k in ckpt["model"])


def test_trainer_spawn_workers():
    grid = BevGrid(range_m=75.2, size=64)
    model = ResNetCenterNet(grid=grid, pretrained=False)
    hist = Trainer(model, _Fake(4, 64), epochs=1, batch_size=2, num_workers=2,
                   device="cpu", amp=False, log_every=0, loader_spawn=True).train()
    assert len(hist["train"]) == 1 and np.isfinite(hist["train"][0])


def test_trainer_stop_after_preserves_schedule(tmp_path):
    grid = BevGrid(range_m=75.2, size=64)
    model = ResNetCenterNet(grid=grid, pretrained=False)
    trainer = Trainer(model, _Fake(4, 64), epochs=10, batch_size=2, device="cpu",
                      amp=False, ckpt_dir=tmp_path, log_every=0, stop_after=2)
    hist = trainer.train()
    assert len(hist["train"]) == 2                       # ran only 2 epochs...
    # ...but the cosine schedule still spans 10: LR after 2 steps of a 10-epoch cosine
    import math
    expect = 1e-3 * (1 + math.cos(math.pi * 2 / 10)) / 2
    assert abs(trainer.scheduler.get_last_lr()[0] - expect) < 1e-9
    assert (tmp_path / "epoch_01.pt").exists()           # settled-epoch checkpoint saved


def test_trainer_resume_continues(tmp_path):
    grid = BevGrid(range_m=75.2, size=64)
    model = ResNetCenterNet(grid=grid, pretrained=False)
    Trainer(model, _Fake(4, 64), _Fake(2, 64), epochs=1, batch_size=2,
            device="cpu", amp=False, ckpt_dir=tmp_path, log_every=0).train()

    # fresh Trainer with a larger epoch budget picks up at epoch 1 from last.pt
    model2 = ResNetCenterNet(grid=grid, pretrained=False)
    t2 = Trainer(model2, _Fake(4, 64), _Fake(2, 64), epochs=2, batch_size=2,
                 device="cpu", amp=False, ckpt_dir=tmp_path, log_every=0)
    hist = t2.train(resume_from=tmp_path / "last.pt")
    assert len(hist["train"]) == 2 and all(np.isfinite(v) for v in hist["train"])
