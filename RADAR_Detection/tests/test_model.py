"""Step 5 gates: encoder shape (5a), encode<->decode round-trip (5b),
forward/backward/predict plumbing (5c)."""
import numpy as np
import torch

from radar_det.data.bev import BevGrid
from radar_det.models.resnet_centernet import _Encoder, ResNetCenterNet
from lidar_gt.boxes import Boxes

_GT = np.array([[10.0, 5.0, 0, 4.6, 2.0, 1.7, 0.3],
                [-20.0, 15.0, 0, 5.0, 2.2, 1.7, -1.2],
                [30.0, -25.0, 0, 4.0, 1.8, 1.7, 2.5]])


def test_encoder_stride4_shape():
    enc = _Encoder(depth=50, pretrained=False, out_ch=64).eval()
    x = torch.zeros(2, 1, 512, 512)  # small input keeps the CPU test fast
    with torch.no_grad():
        y = enc(x)
    assert y.shape == (2, 64, 128, 128)  # stride 4, 64 channels


def test_encoder_depth101_builds():
    enc = _Encoder(depth=101, pretrained=False, out_ch=64)
    assert enc.out_ch == 64


def test_encode_decode_roundtrip():
    """5b: encoding GT boxes then decoding the target maps recovers the boxes."""
    grid = BevGrid()
    model = ResNetCenterNet(grid=grid, pretrained=False)
    boxes = Boxes(_GT)
    feat_h = feat_w = grid.size // model.stride
    targets = model._encode([boxes], [np.zeros(3, bool)], feat_h, feat_w, "cpu")
    dec = model._decode(targets["heatmap"], targets["offset"], targets["size"],
                        targets["orient"], score_thr=0.9)[0]
    assert len(dec) == 3
    for i in range(3):
        d = np.hypot(dec.boxes[:, 0] - _GT[i, 0], dec.boxes[:, 1] - _GT[i, 1])
        j = int(d.argmin())
        assert d[j] < grid.resolution * model.stride          # within one feature pixel
        assert abs(dec.boxes[j, 3] - _GT[i, 3]) < 1e-3         # length
        assert abs(dec.boxes[j, 4] - _GT[i, 4]) < 1e-3         # width
        dyaw = abs(((dec.boxes[j, 6] - _GT[i, 6] + np.pi) % (2 * np.pi)) - np.pi)
        assert dyaw < 1e-3                                     # heading


def test_forward_backward_predict():
    """5c plumbing: finite loss, gradients flow, predict returns one Boxes per image."""
    grid = BevGrid(range_m=75.2, size=128)  # tiny grid keeps the CPU test fast
    model = ResNetCenterNet(grid=grid, pretrained=False).train()
    batch = {
        "image": torch.randn(2, 1, 128, 128),
        "boxes": [Boxes(_GT[:2]), Boxes(_GT[2:])],
        "ignore": [np.zeros(2, bool), np.zeros(1, bool)],
    }
    out = model.forward(batch)
    assert torch.isfinite(out["loss"]) and out["loss"].item() > 0
    out["loss"].backward()
    assert any(p.grad is not None for p in model.parameters())
    preds = model.predict(batch["image"])
    assert len(preds) == 2 and isinstance(preds[0], Boxes)
