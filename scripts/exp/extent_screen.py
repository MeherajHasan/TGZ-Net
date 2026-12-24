"""Settings of the extent rule (share of the axis, largest magnification), chosen on source images only.
Images: the 80 validation and 100 held-out Kvasir-SEG frames of Protocol A, at full size and shrunk to half size (black border).
Score: mean Dice over both sizes and three seeds, at 384 px. No unseen set is read. usage: extent_screen.py [SEED ...]"""
import json, os, sys, numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); sys.path.insert(0, f"{ROOT}/src")
from certipolyp.baselines.registry import build
from certipolyp.data.dataset import load_split, PolypDataset
from certipolyp.engine.trainer import eval_collate
from certipolyp.models.fovea import fovea_grids, warp
S = load_split(f"{ROOT}/splits/protocol_A.json"); V = {"off": None, "area .09 x2 (now)": dict(a_ref=.09, m_max=2.)}
for m in (1.5, 2., 2.5, 3.):
    for f in (.7, .8, .9): V[f"extent {f:.1f} x{m}"] = dict(a_ref=None, m_max=m, fill=f)
TWO = ("extent 0.8 x2.0",)      # also with the unzoomed view of the convolutional branch as a third vote (one more pass)
lg = lambda q: torch.log(q.clamp(1e-6, 1 - 1e-6)) - torch.log1p(-q.clamp(1e-6, 1 - 1e-6))
up = lambda z: F.interpolate(z.float(), size=384, mode="bilinear", align_corners=False)
def shrink(x, y):
    e = lambda t, mode: F.pad(F.interpolate(t, size=192, mode=mode, **({} if mode == "nearest" else dict(align_corners=False, antialias=True))), (96,) * 4)
    mean, std = (torch.tensor(v, device=x.device).view(1, 3, 1, 1) for v in ((.485, .456, .406), (.229, .224, .225)))
    return (e(x * std + mean, "bilinear") - mean) / std, e(y, "nearest")
out = {}
for s in [int(a) for a in sys.argv[1:]] or [0, 1, 2]:
    r = f"{ROOT}/runs/A/dual_cnxf_sw_sdf_sa_swa/seed{s}"; m = build("dual_cnxf_sw_sdf_sa_swa")
    m.load_state_dict(torch.load(f"{r}/{json.load(open(r + '/summary.json'))['selected']}", map_location="cpu")); m = m.cuda().eval()
    dl = DataLoader(PolypDataset(S["val"] + S["calib"], f"{ROOT}/data/raw", size=384, train=False), batch_size=12, num_workers=6, collate_fn=eval_collate)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, y, _, _ in dl:
            x, y = x.cuda(), y.cuda().float(); y = y if y.dim() == 4 else y[:, None]
            for size, (xi, yi) in (("full", (x, y)), ("half", shrink(x, y))):
                pa = torch.sigmoid(up(m.a.predict(xi))); plain = torch.sigmoid(up(m.b.predict(xi)))
                def rec(n, z):
                    p = (z > 0).float(); d = 2 * (p * yi).sum((1, 2, 3)) / (p.sum((1, 2, 3)) + yi.sum((1, 2, 3))).clamp_min(1)
                    out.setdefault((n, size, s), []).extend(d.tolist())
                for n, kw in V.items():
                    if kw is None: rec(n, lg(pa) + lg(plain)); continue
                    gw, gu = fovea_grids(pa, k=17, dil=65, **kw); pb = warp(torch.sigmoid(up(m.b.predict(warp(xi, gw)))), gu)
                    rec(n, lg(pa) + lg(pb))
                    if n in TWO: rec(n + " + plain view", lg(pa) + (lg(pb) + lg(plain)) / 2)
seeds = sorted({k[2] for k in out}); rng = np.random.default_rng(0)
get = lambda n: np.mean([[np.array(out[(n, z, s)]) for z in ("full", "half")] for s in seeds], 0)   # (2 sizes, frames)
ref = get("area .09 x2 (now)")
print(f"{'setting':32s} full    half    mean    against the present rule [95% interval]")
for n in dict.fromkeys(k[0] for k in out):
    g = get(n); d = (g - ref).mean(0); b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    print(f"{n:32s} {g[0].mean():.4f}  {g[1].mean():.4f}  {g.mean():.4f}  {d.mean():+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}]")
