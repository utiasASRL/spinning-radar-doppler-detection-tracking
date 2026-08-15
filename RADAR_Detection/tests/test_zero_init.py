"""zero_init_extra gate: 2-ch RaFD starts as exactly the power-only model — extra-channel
conv1 weights are zero, so the output is invariant to the extra channel at init."""
import torch

from radar_det.data.bev import BevGrid
from radar_det.models.rafd_det import RaFDDetector


def test_zero_init_extra_invariance():
    grid = BevGrid(range_m=75.2, size=256)
    torch.manual_seed(0)
    model = RaFDDetector(grid=grid, in_channels=2, zero_init_extra=True,
                         pretrained=False, n_frames=4).eval()
    conv1 = model.net.backbone.stem[0]
    assert conv1.in_channels == 2
    assert conv1.weight[:, 1:].abs().sum() == 0
    assert conv1.weight[:, :1].abs().sum() > 0

    power = torch.rand(1, 4, 1, 256, 256)
    val_a = torch.zeros(1, 4, 1, 256, 256)
    val_b = torch.rand(1, 4, 1, 256, 256)
    with torch.no_grad():
        out_a = model.predict(torch.cat([power, val_a], dim=2), score_thr=0.0)[0]
        out_b = model.predict(torch.cat([power, val_b], dim=2), score_thr=0.0)[0]
    assert len(out_a) == len(out_b)
    assert torch.allclose(torch.as_tensor(out_a.scores), torch.as_tensor(out_b.scores), atol=1e-6)
