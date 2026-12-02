"""Recovered from user urban_local.py; architecture from lleviraz/urban_segmentation.
Deterministic inference (dropout disabled). Existing local weights required.
"""
import numpy as np

def build_unet():
    """UNet copied from the repo (libs/training.py); only change: dropout flag so eval mode can be deterministic."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DoubleConv(nn.Module):
        def __init__(self, i, o, mid=None):
            super().__init__()
            mid = mid or o
            self.double_conv = nn.Sequential(
                nn.Conv2d(i, mid, 3, padding=1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True),
                nn.Conv2d(mid, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.Dropout2d(0.1))

        def forward(self, x):
            return self.double_conv(x)

    class Down(nn.Module):
        def __init__(self, i, o):
            super().__init__()
            self.maxpool_conv = nn.Sequential(nn.MaxPool2d(2), DoubleConv(i, o))

        def forward(self, x):
            return self.maxpool_conv(x)

    class Up(nn.Module):
        def __init__(self, i, o, bilinear=True):
            super().__init__()
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(i, o, i // 2)

        def forward(self, x1, x2):
            x1 = self.up(x1)
            dy, dx = x2.size(2) - x1.size(2), x2.size(3) - x1.size(3)
            x1 = F.pad(x1, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
            return self.conv(torch.cat([x2, x1], dim=1))

    class OutConv(nn.Module):
        def __init__(self, i, o):
            super().__init__()
            self.conv = nn.Conv2d(i, o, 1)
            self.keep_dropout = False       # original always applies dropout(0.3), even in eval()

        def forward(self, x):
            x = F.dropout2d(x, 0.3, training=self.keep_dropout)
            return self.conv(x)

    class UNet(nn.Module):
        def __init__(self, n_channels=15, n_classes=3, base=64):
            super().__init__()
            f = 2
            self.inc = DoubleConv(n_channels, base)
            self.down1, self.down2 = Down(base, base * 2), Down(base * 2, base * 4)
            self.down3, self.down4 = Down(base * 4, base * 8), Down(base * 8, base * 16 // f)
            self.up1, self.up2 = Up(base * 16, base * 8 // f), Up(base * 8, base * 4 // f)
            self.up3, self.up4 = Up(base * 4, base * 2 // f), Up(base * 2, base)
            self.outc = OutConv(base, n_classes)

        def forward(self, x):
            x1 = self.inc(x); x2 = self.down1(x1); x3 = self.down2(x2)
            x4 = self.down3(x3); x5 = self.down4(x4)
            x = self.up1(x5, x4); x = self.up2(x, x3); x = self.up3(x, x2); x = self.up4(x, x1)
            return self.outc(x)

    return UNet()


def scale_bands(arr):
    """Per-image, per-band min-max to 0..1; NaNs -> band mean (what S2OnlyDataset does in the notebook)."""
    arr = arr.astype("float32").copy()
    arr[~np.isfinite(arr)] = np.nan
    out = np.zeros_like(arr)
    for i in range(arr.shape[0]):
        band = arr[i]
        mean = np.nanmean(band) if np.isfinite(band).any() else 0.0
        band = np.nan_to_num(band, nan=mean)
        lo, hi = band.min(), band.max()
        out[i] = (band - lo) / (hi - lo) if hi > lo else 0.0
    return out


