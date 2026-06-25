"""radar_det — radar BEV object detection on Boreas.

Per-image CNN baseline: Cartesian BEV radar image -> CenterNet -> oriented BEV boxes.
Reuses lidar_gt's Boxes / transforms / bev_iou for box math and evaluation.
"""
__version__ = "0.1.0"
