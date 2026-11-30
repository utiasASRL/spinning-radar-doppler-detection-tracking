"""radar_det — radar object detection and tracking on Boreas-RT.

Detection: Cartesian BEV radar images -> RaFD or SIRA -> oriented BEV boxes, with
optional ego-motion Doppler removal. Tracking: MCTrack with a Doppler velocity prior.
Reuses lidar_gt's Boxes / transforms / bev_iou for box math and evaluation.
"""
__version__ = "0.1.0"
