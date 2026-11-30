"""RADIATE multi-frame sequence dataset for SIRA.

Differs from rafd.data.radiate.RadiateDetection: every one of the T frames carries its
own GT boxes AND track ids (SIRA supervises detection at all frames, Eq 14, and DEst
needs cross-frame object correspondence, Eq 17).
"""
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from rafd.data import geometry as G
from rafd.data.split import list_folders, cartesian_frames, load_annotation


def load_boxes_ids(annotation, frame_idx, margin=0.0):
    """(N,5) in-crop boxes (crop coords) + (N,) track ids for one frame.
    margin: widen the center-in-crop test by this many px (GT-convention experiments)."""
    boxes, ids = [], []
    for tid, track in enumerate(annotation):
        if track.get("class_name") in G.EXCLUDED_CLASSES:
            continue
        bbs = track["bboxes"]
        if not (0 <= frame_idx < len(bbs)) or not bbs[frame_idx]:
            continue
        bb = bbs[frame_idx]
        crop = G.to_crop(G.parse_box(bb["position"], bb["rotation"]))
        if G.center_in_crop(crop, margin=margin):
            boxes.append(crop)
            ids.append(tid)
    if boxes:
        return np.stack(boxes).astype(np.float32), np.array(ids, dtype=np.int64)
    return np.zeros((0, 5), dtype=np.float32), np.zeros((0,), dtype=np.int64)


class RadiateSeq(Dataset):
    def __init__(self, root, which, n_frames=4, tau=1, drop_empty=None):
        self.root = root
        self.which = which
        self.n_frames = n_frames
        self.tau = tau
        self.is_test = which == "test"
        self.drop_empty = (not self.is_test) if drop_empty is None else drop_empty

        self.folders = list_folders(root, which)
        self._ann = {}
        self._files = {}
        self.samples = []
        for folder in self.folders:
            files = cartesian_frames(root, folder)
            ann = load_annotation(root, folder)
            self._files[folder] = files
            self._ann[folder] = ann
            n = min(len(files), len(ann[0]["bboxes"]) if ann else len(files))
            for k in range(n):
                if self.drop_empty and len(load_boxes_ids(ann, k)[0]) == 0:
                    continue
                self.samples.append((folder, k))

    def __len__(self):
        return len(self.samples)

    def _read_crop(self, folder, k):
        files = self._files[folder]
        k = max(0, min(k, len(files) - 1))
        path = os.path.join(self.root, folder, "Navtech_Cartesian", files[k])
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        o = G.CROP_OFFSET
        return img[o:o + G.CROP_SIZE, o:o + G.CROP_SIZE].astype(np.float32) / 255.0

    def frame_ids(self, k):
        """Frame indices [t-(T-1)tau, ..., t], clamped at sequence start."""
        return [max(0, k - (self.n_frames - 1 - j) * self.tau) for j in range(self.n_frames)]

    def __getitem__(self, idx):
        folder, k = self.samples[idx]
        fids = self.frame_ids(k)
        frames = np.stack([self._read_crop(folder, fk) for fk in fids])   # (T,256,256)
        ann = self._ann[folder]
        boxes_t, ids_t = [], []
        for fk in fids:
            b, i = load_boxes_ids(ann, fk)
            boxes_t.append(torch.from_numpy(b))
            ids_t.append(torch.from_numpy(i))
        img = torch.from_numpy(np.ascontiguousarray(frames)).unsqueeze(1)  # (T,1,H,W)
        target = {"boxes_t": boxes_t, "ids_t": ids_t, "boxes": boxes_t[-1],
                  "folder": folder, "frame": k}
        return img, target


def collate(batch):
    imgs = torch.stack([b[0] for b in batch])
    targets = [b[1] for b in batch]
    return imgs, targets
