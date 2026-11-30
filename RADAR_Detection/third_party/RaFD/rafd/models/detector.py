"""Stage-A detector: ResNet-34 backbone + CenterNet oriented head (single-frame)."""
import torch.nn as nn

from .backbone import ResNet34Backbone
from .centernet import CenterHead, encode_targets, compute_loss, decode


class CenterDetector(nn.Module):
    def __init__(self, in_channels=1, feat_ch=64, stride=4, pretrained=False, K=100):
        super().__init__()
        self.backbone = ResNet34Backbone(in_channels, out_ch=feat_ch, pretrained=pretrained)
        self.head = CenterHead(feat_ch, feat_ch)
        self.stride = stride
        self.K = K

    def forward(self, imgs):
        # imgs: [B, T, 1, H, W]; single-frame detector uses the current (last) frame.
        x = imgs[:, -1]                      # [B,1,H,W]
        feat = self.backbone(x)              # [B,C,H/4,W/4]
        return self.head(feat)

    def loss(self, imgs, targets, weights, device):
        boxes_list = [t["boxes"] for t in targets]
        feat_size = imgs.shape[-1] // self.stride
        tgt = encode_targets(boxes_list, feat_size, self.stride, device)
        out = self(imgs)
        return compute_loss(out, tgt, weights)

    def detect(self, imgs, targets=None, score_thr=0.1, K=None):
        out = self(imgs)
        return decode(out, self.stride, K=K or self.K, score_thr=score_thr)
