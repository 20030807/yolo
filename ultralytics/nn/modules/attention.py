# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
Custom attention modules for YOLO-TS with CBAM integration
"""

import torch
import torch.nn as nn

from .conv import Conv, CBAM
from .block import Bottleneck, C2f


class C2f_CBAM(nn.Module):
    """
    C2f with CBAM attention module
    Adds channel and spatial attention after each Bottleneck
    """

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1) for _ in range(n))
        self.cbam = CBAM(c2, kernel_size=7)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        out = self.cv2(torch.cat(y, 1))
        # Apply CBAM attention to the output
        return self.cbam(out)


class CBAMConv(nn.Module):
    """
    Convolution with CBAM attention
    Adds CBAM after the convolution operation
    """

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = Conv(c1, c2, k, s, p, g, d, act)
        self.cbam = CBAM(c2, kernel_size=7)

    def forward(self, x):
        x = self.conv(x)
        return self.cbam(x)


__all__ = ('C2f_CBAM', 'CBAMConv')
