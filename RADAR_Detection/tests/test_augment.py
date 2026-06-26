"""BEV augmentation: box geometry, image<->box consistency, train-only wiring.

The equivariance test is the key gate — it proves the warped image and the
transformed boxes share one coordinate convention (the class of bug that bit the
yaw/z-flip extrinsic). Pure-numpy + lidar_gt, so no on-disk Boreas data needed.
"""
import random
from types import SimpleNamespace
import numpy as np
import torch

from lidar_gt.boxes import Boxes
from radar_det.data.bev import BevGrid
from radar_det.data.augment import BevAugment, AugmentedDataset, build_augment


def _box(x, y, yaw_deg, l=4.0, w=2.0):
    return Boxes(np.array([[x, y, 0.0, l, w, 1.5, np.deg2rad(yaw_deg)]]))


def _angdiff(a, b):
    return abs(((a - b + np.pi) % (2 * np.pi)) - np.pi)


def _grid(size=64):
    return BevGrid(range_m=75.2, size=size)


# ---- box geometry --------------------------------------------------------------
def test_identity_leaves_image_and_boxes_unchanged():
    grid = _grid()
    img = np.random.rand(grid.size, grid.size).astype(np.float32)
    boxes = _box(10, -5, 30)
    out_img, out_boxes, _ = BevAugment(grid).apply(img, boxes, np.array([False]), 0.0, False, False)
    assert np.allclose(out_img, img, atol=1e-5)
    assert np.allclose(out_boxes.boxes, boxes.boxes, atol=1e-9)


def test_box_rotation_90():
    grid = _grid()
    _, out_boxes, _ = BevAugment(grid).apply(
        np.zeros((grid.size, grid.size), np.float32), _box(10, 0, 0), np.array([False]), 90.0, False, False)
    b = out_boxes.boxes[0]
    assert np.allclose(b[:2], [0, 10], atol=1e-9)            # R(90): (10,0)->(0,10)
    assert _angdiff(b[6], np.deg2rad(90)) < 1e-9


def test_hflip_negates_y_and_yaw():
    grid = _grid()
    _, out_boxes, _ = BevAugment(grid).apply(
        np.zeros((grid.size, grid.size), np.float32), _box(10, 5, 30), np.array([False]), 0.0, True, False)
    b = out_boxes.boxes[0]
    assert np.allclose(b[:2], [10, -5], atol=1e-9)           # y -> -y
    assert _angdiff(b[6], np.deg2rad(-30)) < 1e-9            # yaw -> -yaw


def test_vflip_negates_x_and_reflects_yaw():
    grid = _grid()
    _, out_boxes, _ = BevAugment(grid).apply(
        np.zeros((grid.size, grid.size), np.float32), _box(10, 5, 30), np.array([False]), 0.0, False, True)
    b = out_boxes.boxes[0]
    assert np.allclose(b[:2], [-10, 5], atol=1e-9)           # x -> -x
    assert _angdiff(b[6], np.deg2rad(150)) < 1e-9            # yaw -> pi - yaw


# ---- image <-> box consistency (the critical gate) -----------------------------
def test_image_and_boxes_move_together():
    grid = _grid(256)
    x0, y0 = 20.0, -10.0
    col, row = grid.metric_to_pixel(x0, y0)
    col, row = int(round(col)), int(round(row))
    img = np.zeros((grid.size, grid.size), np.float32)
    img[row - 1:row + 2, col - 1:col + 2] = 1.0             # 3x3 marker at the box centre
    boxes = _box(x0, y0, 0.0)
    aug = BevAugment(grid)
    for theta, hflip, vflip in [(37.0, False, False), (113.0, True, False), (-64.0, False, True)]:
        out_img, out_boxes, _ = aug.apply(img, boxes, np.array([False]), theta, hflip, vflip)
        ec, er = grid.metric_to_pixel(out_boxes.boxes[0, 0], out_boxes.boxes[0, 1])
        pr, pc = np.unravel_index(int(np.argmax(out_img)), out_img.shape)
        assert abs(pc - ec) <= 2.0 and abs(pr - er) <= 2.0, (theta, hflip, vflip, pc, pr, ec, er)


# ---- re-crop + ignore alignment ------------------------------------------------
def test_recrop_drops_out_of_range_and_aligns_ignore():
    grid = _grid()
    boxes = Boxes(np.array([
        [74.0, 74.0, 0, 4, 2, 1.5, 0.0],   # radius ~104 -> rotates to (0,104.6), out of +/-75.2
        [0.0,  0.0,  0, 4, 2, 1.5, 0.0],   # stays
    ]))
    ignore = np.array([True, False])
    _, out_boxes, out_ig = BevAugment(grid).apply(
        np.zeros((grid.size, grid.size), np.float32), boxes, ignore, 45.0, False, False)
    assert len(out_boxes) == 1 and len(out_ig) == 1
    assert bool(out_ig[0]) is False                          # the surviving box is the centre one
    assert np.allclose(out_boxes.boxes[0, :2], [0, 0], atol=1e-9)


# ---- misc ----------------------------------------------------------------------
def test_deterministic_with_seeded_rng():
    grid = _grid()
    img = np.random.rand(grid.size, grid.size).astype(np.float32)
    boxes = _box(10, 5, 20)
    i1, b1, _ = BevAugment(grid, rng=random.Random(0))(img, boxes, np.array([False]))
    i2, b2, _ = BevAugment(grid, rng=random.Random(0))(img, boxes, np.array([False]))
    assert np.allclose(i1, i2) and np.allclose(b1.boxes, b2.boxes)


def test_empty_boxes_ok():
    grid = _grid()
    img = np.random.rand(grid.size, grid.size).astype(np.float32)
    out_img, out_boxes, out_ig = BevAugment(grid).apply(img, Boxes.empty(), np.zeros(0, bool), 30.0, True, True)
    assert len(out_boxes) == 0 and len(out_ig) == 0 and out_img.shape == img.shape


class _FakeBase:
    def __len__(self):
        return 3

    def __getitem__(self, i):
        return {"image": torch.zeros(1, 64, 64), "boxes": _box(10, 5, 20),
                "ignore": np.array([False]), "frame_id": str(i), "clip": 0}


def test_augmented_dataset_preserves_keys_and_shapes():
    grid = _grid()
    ds = AugmentedDataset(_FakeBase(), BevAugment(grid, rng=random.Random(1)))
    assert len(ds) == 3
    s = ds[0]
    assert set(s) == {"image", "boxes", "ignore", "frame_id", "clip"}
    assert s["image"].shape == (1, 64, 64) and s["frame_id"] == "0"


def test_build_augment_from_cfg():
    grid = _grid()
    cfg = SimpleNamespace(train=SimpleNamespace(
        augment=SimpleNamespace(rotation_deg=90, p_hflip=0.0, p_vflip=1.0)))
    aug = build_augment(cfg, grid)
    assert aug.rotation_deg == 90 and aug.p_hflip == 0.0 and aug.p_vflip == 1.0
    assert build_augment(SimpleNamespace(train=SimpleNamespace()), grid) is None
