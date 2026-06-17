"""lidar_gt — the FT MS3D Ensemble LiDAR ground-truth labelling pipeline for Boreas.

Pipeline:  build (dataset) -> detect (36 views) -> fuse (KBF+tracks+temporal)
           -> render / evaluate.  See pipeline.py and configs/ensemble_b.yaml.
"""

__version__ = "1.0.0"
