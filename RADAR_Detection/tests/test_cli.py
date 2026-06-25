"""Step 8 gate: the production config loads and builds a Detector."""
from pathlib import Path

from radar_det.util.config import load_config
from radar_det.data.bev import BevGrid
from radar_det.models.build import build_detector
from radar_det.models.base import Detector

CFG = Path(__file__).parent.parent / "configs" / "resnet50_centernet.yaml"


def test_config_loads_and_builds_model():
    cfg = load_config(str(CFG))
    assert cfg.name == "resnet50_centernet"
    assert cfg.data.bev.size == 1024 and cfg.data.bev.range_m == 75.2
    grid = BevGrid(range_m=cfg.data.bev.range_m, size=cfg.data.bev.size)
    cfg.model.pretrained = False  # avoid a weight download in the unit test
    model = build_detector(cfg.model, grid)
    assert isinstance(model, Detector)
