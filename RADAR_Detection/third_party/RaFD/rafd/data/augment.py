"""BEV augmentation: random rotation about the radar center + horizontal flip.

Applied consistently to all T frames, the current-frame boxes, and flow pairs. Radar is ~rotation-
symmetric about the sensor, so this is label-preserving. ego-pose is not augmented (unused when
ego_align is off). Box orientation transforms: rotation by `deg` -> theta - deg (cv2 convention);
horizontal flip -> theta -> -theta, cx -> (S-1)-cx.
"""
import cv2
import numpy as np

from .geometry import CROP_SIZE, CROP_CENTER


def augment_sample(frames, boxes, flow_pairs=None, rng=None):
    """frames [T,H,W] float; boxes (N,5); flow_pairs (M,4) or None. Returns augmented copies."""
    rng = rng or np.random
    deg = float(rng.uniform(0, 360))
    flip = rng.rand() < 0.5
    S = CROP_SIZE
    M = cv2.getRotationMatrix2D((CROP_CENTER, CROP_CENTER), deg, 1.0)

    out = np.empty_like(frames)
    for t in range(frames.shape[0]):
        f = cv2.warpAffine(frames[t], M, (S, S), flags=cv2.INTER_LINEAR, borderValue=0.0)
        if flip:
            f = cv2.flip(f, 1)
        out[t] = f

    def xf_pts(pts):
        # pts (K,2) -> rotate by M then (optional) horizontal flip
        p = (M[:, :2] @ pts.T + M[:, 2:3]).T
        if flip:
            p[:, 0] = (S - 1) - p[:, 0]
        return p

    rad = np.deg2rad(deg)
    boxes = boxes.copy()
    if len(boxes):
        boxes[:, :2] = xf_pts(boxes[:, :2])
        theta = boxes[:, 4] - rad
        if flip:
            theta = -theta
        boxes[:, 4] = theta
    if flow_pairs is not None and len(flow_pairs):
        flow_pairs = flow_pairs.copy()
        flow_pairs[:, :2] = xf_pts(flow_pairs[:, :2])
        flow_pairs[:, 2:4] = xf_pts(flow_pairs[:, 2:4])
    return out, boxes, flow_pairs
