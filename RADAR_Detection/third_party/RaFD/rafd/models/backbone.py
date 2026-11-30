"""ResNet-34 backbone + CenterNet-style deconv neck -> stride-4 feature map.

Input:  [B, 1, 256, 256]  (single-channel radar crop)
Output: [B, out_ch, 64, 64]  (stride 4)
"""
import torch
import torch.nn as nn
from torchvision.models import resnet34


def _resnet34(pretrained):
    """Load resnet34 across torchvision APIs (weights=... on >=0.13, pretrained=... before)."""
    try:
        from torchvision.models import ResNet34_Weights
        w = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        return resnet34(weights=w)
    except ImportError:
        return resnet34(pretrained=pretrained)


class DeconvNeck(nn.Module):
    """Transposed-conv upsampling from stride 32 to `out_stride` (each block halves stride)."""
    def __init__(self, in_ch=512, out_ch=64, out_stride=4):
        super().__init__()
        import math
        n = int(round(math.log2(32 / out_stride)))          # blocks: stride4->3, stride2->4
        chans = [256, 128] + [out_ch] * (n - 2)
        chans = chans[:n]
        chans[-1] = out_ch
        layers = []
        c = in_ch
        for oc in chans:
            layers += [
                nn.ConvTranspose2d(c, oc, 4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(oc),
                nn.ReLU(inplace=True),
            ]
            c = oc
        self.up = nn.Sequential(*layers)

    def forward(self, x):
        return self.up(x)


class ResNet34Backbone(nn.Module):
    def __init__(self, in_channels=1, out_ch=64, pretrained=False, out_stride=4):
        super().__init__()
        net = _resnet34(pretrained)
        # adapt first conv to `in_channels`
        old = net.conv1
        net.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained and in_channels == 1:
            with torch.no_grad():
                net.conv1.weight.copy_(old.weight.sum(dim=1, keepdim=True))
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)  # stride 4
        self.layer1 = net.layer1   # stride 4,  64ch
        self.layer2 = net.layer2   # stride 8,  128ch
        self.layer3 = net.layer3   # stride 16, 256ch
        self.layer4 = net.layer4   # stride 32, 512ch
        self.neck = DeconvNeck(512, out_ch, out_stride=out_stride)
        self.out_ch = out_ch

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)          # [B,512,8,8]
        return self.neck(x)         # [B,out_ch,64,64]
