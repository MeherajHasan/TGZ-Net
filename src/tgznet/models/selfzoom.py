"""The scheme of SegMaR (Jia et al., CVPR 2022) built from our own networks and our own zoom, for a direct comparison.
One network segments the frame, its own mask guides the zoom, the same network segments the zoomed frame, and this second
pass mapped back is the result (no fusion with the first pass). In training, the frames are magnified with the ground-truth
mask. Here half of the frames of each batch are magnified, so that the shared network keeps its first pass.
This is not the original SegMaR: network, zoom rule, losses and data are those of this project."""
import torch
import torch.nn.functional as F
from .fovea import fovea_grids, warp

KW = dict(a_ref=None, m_max=2.0, k=17, dil=65)


def as_self_zoom(m):
    base = type(m)

    class SelfZoom(base):
        def training_step(self, x, y):
            y4 = (y if y.dim() == 4 else y[:, None]).float()
            keep = (torch.rand(x.shape[0], device=x.device) < 0.5).view(-1, 1, 1, 1)
            gw, _ = fovea_grids(y4, **KW)
            xz, yz = warp(x, gw).to(x.dtype), (warp(y4, gw) > 0.5).to(y4.dtype)
            yn = torch.where(keep, yz, y4)
            return super().training_step(torch.where(keep, xz, x), yn if y.dim() == 4 else yn[:, 0])

        def predict(self, x):
            up = lambda z: torch.sigmoid(F.interpolate(z.float(), size=x.shape[-2:], mode="bilinear", align_corners=False))
            gw, gu = fovea_grids(up(super().predict(x)), **KW)
            q = warp(up(super().predict(warp(x, gw))), gu).clamp(1e-6, 1 - 1e-6)
            return torch.log(q) - torch.log1p(-q)

    m.__class__ = SelfZoom
    return m
