"""RADIATE radar detection dataset (single- and multi-frame).

Returns model-agnostic samples: raw radar crops + oriented GT boxes for the current frame.
Target/heatmap encoding is done model-side so the dataset stays reusable across stages.
"""
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from . import geometry as G
from .split import list_folders, cartesian_frames, load_annotation
from .pose import FolderPose


class RadiateDetection(Dataset):
    def __init__(self, root, which, n_frames=1, tau=1, drop_empty=None, cache=None,
                 return_pose=False, return_flow=False, augment=False):
        """
        root: /raid/dli/radiate
        which: 'good_weather' | 'good_and_bad_weather' | 'test'
        n_frames: number of frames per sample (current + history), history at stride `tau`
        tau: frame gap (1 -> consecutive, dt=0.25s)
        drop_empty: drop frames with 0 in-crop GT (default: True for train, False for test)
        """
        self.root = root
        self.which = which
        self.n_frames = n_frames
        self.tau = tau
        self.is_test = which == "test"
        if drop_empty is None:
            drop_empty = not self.is_test
        self.drop_empty = drop_empty
        self.return_pose = return_pose
        self.return_flow = return_flow
        self.augment = augment and not self.is_test

        self.folders = list_folders(root, which)
        self._ann = {}          # folder -> parsed annotations.json
        self._files = {}        # folder -> sorted cartesian filenames
        self._pose = {}         # folder -> FolderPose (lazy)
        self.samples = []       # list of (folder, frame_idx)
        self._build_index()

    def _folder_pose(self, folder):
        if folder not in self._pose:
            self._pose[folder] = FolderPose(self.root, folder)
        return self._pose[folder]

    def _build_index(self):
        for folder in self.folders:
            files = cartesian_frames(self.root, folder)
            ann = load_annotation(self.root, folder)
            self._files[folder] = files
            self._ann[folder] = ann
            n = min(len(files), len(ann[0]["bboxes"]) if ann else len(files))
            for k in range(n):
                if self.drop_empty:
                    boxes = G.load_boxes(ann, k)
                    if len(boxes) == 0:
                        continue
                self.samples.append((folder, k))

    def __len__(self):
        return len(self.samples)

    def _read_crop(self, folder, k):
        """Read one native-res center crop [256,256] float32 in [0,1]."""
        files = self._files[folder]
        k = max(0, min(k, len(files) - 1))
        path = os.path.join(self.root, folder, "Navtech_Cartesian", files[k])
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)      # (1152,1152) uint8
        o = G.CROP_OFFSET
        crop = img[o:o + G.CROP_SIZE, o:o + G.CROP_SIZE]
        return crop.astype(np.float32) / 255.0

    def __getitem__(self, idx):
        folder, k = self.samples[idx]
        # frames ordered [t-(n-1)tau, ..., t-tau, t]; clamp history at sequence start
        frame_ids = [k - (self.n_frames - 1 - j) * self.tau for j in range(self.n_frames)]
        frames = np.stack([self._read_crop(folder, fk) for fk in frame_ids])  # (T,256,256)
        boxes = G.load_boxes(self._ann[folder], k)         # (N,5) crop coords, current frame
        flow_pairs = None
        if self.return_flow and self.n_frames > 1:
            flow_pairs = G.load_flow_pairs(self._ann[folder], k, k - self.tau)  # (M,4)

        if self.augment:
            from .augment import augment_sample
            frames, boxes, flow_pairs = augment_sample(frames, boxes, flow_pairs)

        img = torch.from_numpy(np.ascontiguousarray(frames)).unsqueeze(1)     # (T,1,256,256)
        target = {
            "boxes": torch.from_numpy(boxes),              # (N,5): cx,cy,w,h,theta
            "folder": folder,
            "frame": k,
        }
        if self.return_pose and self.n_frames > 1:
            fp = self._folder_pose(folder)
            # relative BEV transform mapping each frame -> current frame (last); (dtheta,tx,ty) native px
            rel = []
            for fk in frame_ids:
                fk = max(0, min(fk, len(self._files[folder]) - 1))
                rel.append(fp.relative_bev(fk, k))
            target["pose"] = torch.tensor(rel, dtype=torch.float32)   # (T,3)
        if flow_pairs is not None:
            target["flow_pairs"] = torch.from_numpy(flow_pairs)
        return img, target


def collate(batch):
    """Stack images [B,T,1,H,W]; keep targets as a list (variable N)."""
    imgs = torch.stack([b[0] for b in batch])
    targets = [b[1] for b in batch]
    return imgs, targets
