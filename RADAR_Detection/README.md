# RADAR_Detection

Radar BEV object detection on the Boreas dataset. Per-image CNN baseline:
Cartesian BEV radar image → ResNet50/101 + CenterNet → oriented BEV boxes (Vehicle).

Ground truth comes from the lidar pipeline (`final_ps_dict.pkl`, lidar frame),
synced into each radar frame. Box math / evaluation reuse `lidar_gt`.

## Layout
```
src/radar_det/
  data/    radar BEV images, lidar->radar label sync, torch Dataset
  models/  Detector interface + one self-contained model per file (resnet_centernet)
  train/   training loop, optim, checkpointing
  eval/    run a split -> BEV AP
  viz/     overlay GT/pred on radar BEV
  util/    config + helpers
configs/   per-model yaml
tests/
```

## Locked config
- Input: Cartesian BEV, center-cropped to the lidar extent ±75.2 m (MS3D
  POINT_CLOUD_RANGE) at 1024×1024 → 0.147 m/px (RAS6 radar: 0.0438 m range res,
  0.9° azimuth, 300 m max range).
- Model: CenterNet (ResNet50/101 backbone), single class "Vehicle".
- Labels: MS3D pseudo-GT; class-sign = ignore mask (negatives excluded from loss).

## Environment
Conda env `radar` (cloned from `ms3d`): torch 1.8.1+cu111, torchvision 0.9.1,
pyboreas + lidar_gt editable. Install this package without touching torch:
```
conda activate radar
pip install -e RADAR_Detection --no-deps
```
