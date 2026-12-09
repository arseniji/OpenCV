"""Compact ready-to-run U-Net, with encoder/decoder skip connections.

Architecture references: Ronneberger et al., arXiv:1505.04597;
https://github.com/milesial/Pytorch-UNet (ready example to study).
This small classroom implementation is written here; no pretrained weights.
"""
import torch
from torch import nn
from torch.nn import functional as F


class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True))


class TinyUNet(nn.Module):
    def __init__(self, classes=19, width=8):
        super().__init__()
        self.a = DoubleConv(3, width)
        self.b = DoubleConv(width, width * 2)
        self.c = DoubleConv(width * 2, width * 4)
        self.d = DoubleConv(width * 4, width * 8)
        self.u2 = DoubleConv(width * 12, width * 4)
        self.u1 = DoubleConv(width * 6, width * 2)
        self.u0 = DoubleConv(width * 3, width)
        self.head = nn.Conv2d(width, classes, 1)

    def forward(self, x):
        a = self.a(x)
        b = self.b(F.max_pool2d(a, 2))
        c = self.c(F.max_pool2d(b, 2))
        d = self.d(F.max_pool2d(c, 2))
        c = self.u2(torch.cat([F.interpolate(d, size=c.shape[-2:], mode="bilinear", align_corners=False), c], 1))
        b = self.u1(torch.cat([F.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1))
        a = self.u0(torch.cat([F.interpolate(b, size=a.shape[-2:], mode="bilinear", align_corners=False), a], 1))
        return self.head(a)
