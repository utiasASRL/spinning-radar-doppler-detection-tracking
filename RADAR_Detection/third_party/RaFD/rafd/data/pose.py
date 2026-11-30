"""Ego-pose from RADIATE GPS_IMU_Twist, and relative BEV transforms for frame alignment.

Each GPS_IMU_Twist/NNNNNN.txt: line1 = lat,lon,alt ; line5 = orientation quaternion (x,y,z,w).
Timestamps come from <sensor>.txt files ("Frame: N Time: <unix>").

Radar BEV image convention (from SDK __get_projected_bbox): radar at pixel center;
forward (vehicle heading) = image up (-row), right = +col; CART_RES m/pixel.
"""
import os
import bisect
import numpy as np

from .geometry import CART_RES, CART_CENTER

R_EARTH = 6378137.0


def read_timestamps(path):
    """Parse a '<sensor>.txt' file -> np.array of unix times (index k -> frame k+1)."""
    times = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 4 and parts[0] == "Frame:":
                times.append(float(parts[3]))
    return np.asarray(times)


def _yaw_from_quat(x, y, z, w):
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class FolderPose:
    """Lazily reads and caches per-folder GPS/IMU absolute poses; syncs to radar frames.

    Some RADIATE folders ship no GPS_IMU_Twist data; there we fall back to zero ego-motion
    (relative_bev -> all zeros), so multi-frame training still runs (no ego alignment)."""
    def __init__(self, root, folder):
        self.dir = os.path.join(root, folder)
        gps_txt = os.path.join(self.dir, "GPS_IMU_Twist.txt")
        gps_dir = os.path.join(self.dir, "GPS_IMU_Twist")
        self.available = os.path.isfile(gps_txt) and os.path.isdir(gps_dir)
        self.radar_times = read_timestamps(os.path.join(self.dir, "Navtech_Cartesian.txt"))
        self.gps_times = read_timestamps(gps_txt) if self.available else None
        if self.gps_times is None or len(self.gps_times) == 0:
            self.available = False
            self.gps_times = None
        self._pose_cache = {}
        self._lat0 = self._lon0 = None

    def _read_gps(self, gps_idx):
        p = os.path.join(self.dir, "GPS_IMU_Twist", f"{gps_idx + 1:06d}.txt")
        try:
            with open(p, encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
            lat, lon, _ = [float(v) for v in lines[0].split(",")]
            qx, qy, qz, qw = [float(v) for v in lines[4].split(",")]
        except (FileNotFoundError, IndexError, ValueError):
            return None
        return lat, lon, _yaw_from_quat(qx, qy, qz, qw)

    def abs_pose(self, radar_k):
        """World pose (x_east_m, y_north_m, yaw), or None if the synced GPS sample is missing."""
        if radar_k in self._pose_cache:
            return self._pose_cache[radar_k]
        t = self.radar_times[min(radar_k, len(self.radar_times) - 1)]
        gi = int(np.argmin(np.abs(self.gps_times - t)))
        g = self._read_gps(gi)
        if g is None:
            self._pose_cache[radar_k] = None
            return None
        lat, lon, yaw = g
        if self._lat0 is None:
            self._lat0, self._lon0 = lat, lon
        x = np.deg2rad(lon - self._lon0) * np.cos(np.deg2rad(self._lat0)) * R_EARTH
        y = np.deg2rad(lat - self._lat0) * R_EARTH
        pose = (x, y, yaw)
        self._pose_cache[radar_k] = pose
        return pose

    def relative_bev(self, k_from, k_to):
        """Rigid transform mapping a point in frame k_from's BEV into frame k_to's BEV.

        Returns (dtheta, tx_pix, ty_pix): rotate by dtheta about image center then translate
        (in pixels), for use with an affine warp. Static world -> near-zero flow after warp.
        """
        if not self.available:
            return (0.0, 0.0, 0.0)
        p0, p1 = self.abs_pose(k_from), self.abs_pose(k_to)
        if p0 is None or p1 is None:
            return (0.0, 0.0, 0.0)
        x0, y0, yaw0 = p0
        x1, y1, yaw1 = p1
        dtheta = yaw1 - yaw0
        # world translation of ego between frames
        dx_w, dy_w = x0 - x1, y0 - y1
        # rotate world delta into frame k_to's body frame: forward = heading yaw1
        c, s = np.cos(-yaw1), np.sin(-yaw1)
        fwd = c * dx_w - s * dy_w        # not used directly; kept for clarity
        lat = s * dx_w + c * dy_w
        # body -> image pixels: forward = image up (-row), right = +col
        # (returned in pixels at native CART_RES)
        tx_pix = lat / CART_RES
        ty_pix = -fwd / CART_RES
        return dtheta, tx_pix, ty_pix
