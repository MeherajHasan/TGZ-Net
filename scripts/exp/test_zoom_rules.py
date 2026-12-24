"""Checks of the two zoom rules: run-name tokens, extent rule = the version tested as aref=99, inverse warp, identity cases."""
import os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from certipolyp.baselines.registry import _fov_kw
from certipolyp.models.fovea import fovea_grids, warp
assert _fov_kw(["fovd65a09p0"]) == dict(dil=65, a_ref=.09, p_train=0.) and _fov_kw(["fovd65a05p50"]) == dict(dil=65, a_ref=.05, p_train=.5)
assert _fov_kw(["fovd65a09p0g10"]) == dict(dil=65, a_ref=.09, p_train=0., gamma=1.) and _fov_kw(["fov"]) is True and _fov_kw(["sa"]) is False
assert _fov_kw(["fovd65e80m20p0"]) == dict(dil=65, a_ref=None, fill=.8, m_max=2., p_train=0.)
p = torch.zeros(6, 1, 384, 384)
for i, (w, h) in enumerate(((10, 10), (40, 60), (120, 90), (250, 200), (380, 380), (0, 0))): p[i, :, :h, :w].fill_(.95) if i == 4 else p[i, :, 60:60 + h, 50:50 + w].fill_(.95)
a, b = fovea_grids(p, None, 2., dil=65, extras=True), fovea_grids(p, 99, 2., dil=65, extras=True)
assert all(torch.equal(x, y) for x, y in zip(a, b))
z = warp(p, a[0]); print("share of the frame, before and after:", [(round(u, 3), round(v, 3)) for u, v in zip((p > .5).float().mean((1, 2, 3)).tolist(), (z > .5).float().mean((1, 2, 3)).tolist())])
back = warp(z, a[1]); i = ((back > .5) & (p > .5)).sum((1, 2, 3)); print("Dice after zoom and inverse:", [round(v, 4) for v in (2 * i / ((back > .5).sum((1, 2, 3)) + (p > .5).sum((1, 2, 3))).clamp_min(1)).tolist()])
print("ok")
