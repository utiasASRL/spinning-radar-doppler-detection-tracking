"""TempoRadar/SIRA backbone: ResNet encoder + U-Net decoder with 3 skip connections.

TempoRadar Fig 5 / Appendix A: "three skip connections ... gradually up-sample the
features from a deeper layer ... down-sampled with a ratio of 4" -> [B, C, H/4, W/4].
Per-level op (paper 3.1): bilinear upsample -> conv -> BN -> ReLU -> concat skip.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _resnet(depth, pretrained):
    from torchvision.models import resnet18, resnet34
    ctor = {18: resnet18, 34: resnet34}[depth]
    try:
        from torchvision.models import ResNet18_Weights, ResNet34_Weights
        weights = {18: ResNet18_Weights, 34: ResNet34_Weights}[depth]
        return ctor(weights=weights.IMAGENET1K_V1 if pretrained else None)
    except ImportError:
        return ctor(pretrained=pretrained)


class _Up(nn.Module):
    """Upsample deep features 2x, fuse with the skip, and mix: up->conv->BN->ReLU->cat->conv."""
    def __init__(self, deep_ch, skip_ch, out_ch):
        super().__init__()
        self.pre = nn.Sequential(
            nn.Conv2d(deep_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.post = nn.Sequential(
            nn.Conv2d(out_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))

    def forward(self, deep, skip):
        x = F.interpolate(deep, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.pre(x)
        return self.post(torch.cat([x, skip], dim=1))


class SkipResNet(nn.Module):
    def __init__(self, depth=34, in_channels=2, out_ch=64, pretrained=False):
        super().__init__()
        net = _resnet(depth, pretrained)
        old = net.conv1
        net.conv1 = nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False)
        if pretrained:
            with torch.no_grad():
                w = old.weight.mean(dim=1, keepdim=True)      # grayscale-collapse RGB kernel
                net.conv1.weight.copy_(w.expand(-1, in_channels, -1, -1) / in_channels)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)  # stride 4
        self.layer1 = net.layer1   # stride 4,  64
        self.layer2 = net.layer2   # stride 8,  128
        self.layer3 = net.layer3   # stride 16, 256
        self.layer4 = net.layer4   # stride 32, 512
        self.up3 = _Up(512, 256, 256)   # 32 -> 16
        self.up2 = _Up(256, 128, 128)   # 16 -> 8
        self.up1 = _Up(128, 64, out_ch)  # 8 -> 4
        self.out_ch = out_ch

    def forward(self, x):
        x = self.stem(x)
        c1 = self.layer1(x)     # [B,64,64,64]
        c2 = self.layer2(c1)    # [B,128,32,32]
        c3 = self.layer3(c2)    # [B,256,16,16]
        c4 = self.layer4(c3)    # [B,512,8,8]
        x = self.up3(c4, c3)
        x = self.up2(x, c2)
        return self.up1(x, c1)  # [B,out_ch,64,64]
