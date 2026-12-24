"""Vanilla U-Net (Ronneberger et al., 2015) and UNet++ (Zhou et al., 2018), trained from scratch."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, base=64):
        super().__init__()
        c = [base * 2 ** i for i in range(5)]
        self.enc = nn.ModuleList([block(3, c[0])] + [block(c[i], c[i + 1]) for i in range(4)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, 2) for i in range(4)])
        self.dec = nn.ModuleList([block(2 * c[i], c[i]) for i in range(4)])
        self.head = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        feats = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            feats.append(x)
        x = feats[-1]
        for i in reversed(range(4)):
            x = self.dec[i](torch.cat([self.up[i](x), feats[i]], 1))
        return [self.head(x)]


class UNetPP(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        c = [base * 2 ** i for i in range(5)]
        self.n = {}
        self.nodes = nn.ModuleDict()
        for j in range(5):  # depth j (column 0 is encoder)
            for i in range(5 - j):
                cin = 3 if (i == 0 and j == 0) else (c[i - 1] if j == 0 else c[i] * j + c[i + 1])
                self.nodes[f"{i}_{j}"] = block(cin, c[i])
        self.head = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        X = {}
        for i in range(5):
            X[(i, 0)] = self.nodes[f"{i}_0"](x if i == 0 else F.max_pool2d(X[(i - 1, 0)], 2))
        for j in range(1, 5):
            for i in range(5 - j):
                up = F.interpolate(X[(i + 1, j - 1)], scale_factor=2, mode="bilinear", align_corners=False)
                X[(i, j)] = self.nodes[f"{i}_{j}"](torch.cat([X[(i, k)] for k in range(j)] + [up], 1))
        return [self.head(X[(0, 4)])]
