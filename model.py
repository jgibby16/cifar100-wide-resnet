"""
model.py
========
Pre-activation Wide Residual Network for 32x32 images.

Depth is 6N + 4 and width is set by the multiplier k, so N=2, k=8 is WRN-16-8.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PreActivation(nn.Module):
    """Pre-activation block: norm, ReLU, conv, norm, ReLU, (dropout), conv, plus skip."""

    def __init__(self, in_channels, out_channels, stride=1, dropout=0.0):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
            self.projection = True
        else:
            self.shortcut = nn.Identity()
            self.projection = False

    def forward(self, x):
        out = F.relu(self.norm1(x))
        if self.projection:
            shortcut = self.shortcut(out)
        else:
            shortcut = x
        out = self.conv1(out)
        out = F.relu(self.norm2(out))
        out = self.dropout(out)
        out = self.conv2(out)
        out += shortcut
        return out


class WideNet(nn.Module):
    def __init__(self, N, k, dropout=0.0, num_classes=100):
        super().__init__()
        widths = [16, 16 * k, 32 * k, 64 * k]
        self.conv1 = nn.Conv2d(3, widths[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.layer1 = self._make_layer(N, widths[0], widths[1], stride=1, dropout=dropout)
        self.layer2 = self._make_layer(N, widths[1], widths[2], stride=2, dropout=dropout)
        self.layer3 = self._make_layer(N, widths[2], widths[3], stride=2, dropout=dropout)
        self.norm = nn.BatchNorm2d(widths[3])
        self.fc = nn.Linear(widths[3], num_classes)

    def _make_layer(self, num_blocks, in_channels, out_channels, stride, dropout=0.0):
        layers = [PreActivation(in_channels, out_channels, stride, dropout)]
        for _ in range(num_blocks - 1):
            layers.append(PreActivation(out_channels, out_channels, stride=1, dropout=dropout))
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.relu(self.norm(out))
        out = F.adaptive_avg_pool2d(out, 1)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out
