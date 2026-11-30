"""lidar_gt — the FT MS3D Ensemble LiDAR ground-truth labelling pipeline for Boreas.

Pipeline:  build (dataset) -> detect (12 views) -> fuse (KBF+tracks+temporal)
           -> mctrack -> ct_track -> transfer.  See pipeline.py and
           configs/zfull/zfull_ms3d.yaml.
"""

__version__ = "1.0.0"
