"""Shared frame schema across datasets."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class FrameSample:
    frame_id: str                        # e.g. "1733330730809936"
    lidar_path: Path                     # absolute path to .bin
    image_path: Optional[Path]           # absolute path to .png (None if no camera frame)
    lidar2img: Optional[np.ndarray]      # 4x4 if camera available
    timestamp_us: Optional[int] = None   # microseconds, if known
