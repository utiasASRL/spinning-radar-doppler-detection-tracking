"""Ego-motion BEV warp: align a source (history) feature/image map into the current frame.

pose = (dtheta, tx_native, ty_native): transform mapping a point in the SOURCE frame's BEV
into the CURRENT frame's BEV (rotation about the radar center + translation in native pixels).
We resample the source so its content lands where it belongs in the current frame.
"""
import torch
import torch.nn.functional as F

from ..data.geometry import CROP_SIZE


def warp_to_current(feat, pose, crop_size=CROP_SIZE):
    """feat [B,C,S,S], pose [B,3]=(dtheta,tx_native,ty_native) -> warped [B,C,S,S]."""
    B, C, S, _ = feat.shape
    scale = S / crop_size                      # native-crop px -> feature px
    dth = pose[:, 0]
    tx = pose[:, 1] * scale / (S / 2.0)        # normalized [-1,1] translation
    ty = pose[:, 2] * scale / (S / 2.0)
    cd, sd = torch.cos(dth), torch.sin(dth)
    # inverse transform p_src = R(-dth) (p_cur - t); affine_grid maps output->input
    theta = torch.zeros(B, 2, 3, device=feat.device, dtype=feat.dtype)
    theta[:, 0, 0] = cd
    theta[:, 0, 1] = sd
    theta[:, 0, 2] = -(cd * tx + sd * ty)
    theta[:, 1, 0] = -sd
    theta[:, 1, 1] = cd
    theta[:, 1, 2] = -(-sd * tx + cd * ty)
    grid = F.affine_grid(theta, feat.shape, align_corners=False)
    return F.grid_sample(feat, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
