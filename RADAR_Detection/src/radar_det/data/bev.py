"""BevGrid — the metric <-> pixel mapping for the Cartesian radar BEV image.

The BEV image is the square Cartesian scan produced by pyboreas'
`Radar.polar_to_cart(cart_resolution, cart_pixel_width)`. This class owns the one
coordinate convention everything else (label encoding, drawing, decoding) must
agree on, and it is defined to match pyboreas' `radar_polar_to_cartesian` exactly:

    center = (size - 1) / 2          # both even and odd `size`
    col = center + y / resolution    # +y (radar left) -> increasing column
    row = center - x / resolution    # +x (radar forward) -> decreasing row (up)

so a point straight ahead sits above the image centre, and the ego is at the
centre pixel. Pixel coordinates are returned as floats `(col, row)`; callers
round only when they need integer indices (CenterNet keeps the sub-pixel part).
"""
from __future__ import annotations
import numpy as np


class BevGrid:
    """Square BEV grid. Give the crop half-extent `range_m` plus *either* a pixel
    `resolution` (m/px) *or* an image `size` (px); the other is derived so the
    covered extent is exactly `range_m`. Default is the production grid: the lidar
    POINT_CLOUD_RANGE extent (±75.2 m) at 1024 px (≈0.147 m/px)."""

    def __init__(self, range_m: float = 75.2, resolution: float = None, size: int = None):
        if resolution is not None and size is not None:
            raise ValueError("provide at most one of `resolution` or `size`")
        self.range_m = float(range_m)
        if resolution is not None:
            size = int(round(2 * self.range_m / float(resolution)))
        elif size is None:
            size = 1024  # production default
        self.size = int(size)
        self.resolution = 2 * self.range_m / self.size  # exact for the given extent
        self.center = (self.size - 1) / 2.0

    def metric_to_pixel(self, x, y):
        """Radar-frame metric (x forward, y left) -> continuous pixel (col, row)."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        col = self.center + y / self.resolution
        row = self.center - x / self.resolution
        return col, row

    def pixel_to_metric(self, col, row):
        """Continuous pixel (col, row) -> radar-frame metric (x forward, y left)."""
        col = np.asarray(col, dtype=np.float64)
        row = np.asarray(row, dtype=np.float64)
        x = (self.center - row) * self.resolution
        y = (col - self.center) * self.resolution
        return x, y

    def in_bounds(self, col, row):
        """Boolean mask: pixel(s) inside the [0, size-1] image extent."""
        col = np.asarray(col)
        row = np.asarray(row)
        return (col >= 0) & (col <= self.size - 1) & (row >= 0) & (row <= self.size - 1)
