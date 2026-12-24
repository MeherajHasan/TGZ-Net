"""Qualitative figure: input + GT, two strongest baselines, plain dual, the zoomed CNN input (with warp grid), TGZ-Net.
Seed-0 checkpoints, Protocol A, 384 input, CPU. Frames were picked from the seed-0 per-image CSVs to show: a tiny
polyp, a small polyp, a large polyp (little zoom) and a failure. usage: python scripts/exp/make_qualitative.py"""
import os, sys
os.environ.setdefault("FUSE", "poe")  # final fusion rule of TGZ-Net (also used for the dual-network column)
import numpy as np, torch, torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, f"{ROOT}/src")
from certipolyp.baselines.registry import build
from certipolyp.data.dataset import PolypDataset, load_split
from certipolyp.models import fovea as fv
from certipolyp.models.fovea import warp

FRAMES = [("CVC-ColonDB", "images/341.png", "CVC-ColonDB\ntiny polyp (0.4%)"),
          ("ETIS-LaribPolypDB", "images/103.png", "ETIS-LaribPolypDB\nsmall polyp (1.8%)"),
          ("CVC-ClinicDB", "image/306.png", "CVC-ClinicDB\nlarge polyp (23%)"),
          ("ETIS-LaribPolypDB", "images/191.png", "ETIS-LaribPolypDB\nfailure case (0.1%)")]
FRAMES = [FRAMES[int(i)] for i in os.environ.get("ROWS", "0,1,2,3").split(",")]  # the 12-page paper shows rows 0, 2, 3
COL = {"Polyp-PVT+aug": "Polyp-PVT\n(our augmentation)", "EMCAD-B2+aug": "EMCAD-B2\n(our augmentation)",
       "Dual (no zoom)": "Dual network\n(no zoom)", "Zoomed CNN input": "Zoomed\nconvolutional input",
       "TGZ-Net (ours)": "TGZ-Net\n(ours)", "Input + GT": "Input with\nground truth"}
NAVY, RED = "#0f4a96", "#d62f30"
MODELS = [("Polyp-PVT+aug", "polyp_pvt_sa_swa"), ("EMCAD-B2+aug", "plug_emcad_b2_sa_swa"), ("Dual (no zoom)", "dual_cnxf_sw_sdf_sa_swa")]
S = load_split(f"{ROOT}/splits/protocol_A.json")
pairs = []
for st, key, _ in FRAMES:
    pairs.append(next(p for p in S["test"][st] if p[0].endswith(key)))
ds = PolypDataset(pairs, f"{ROOT}/data/raw", size=384, train=False)
items = [ds[i] for i in range(len(pairs))]
x = torch.stack([it[0] for it in items])
fulls = [it[2].numpy() for it in items]


def load(name, src=None):
    m = build(name).eval()
    r = f"{ROOT}/runs/A/{src or name}/seed0"
    import json
    m.load_state_dict(torch.load(f"{r}/{json.load(open(f'{r}/summary.json'))['selected']}", map_location="cpu"), strict=False)
    return m


preds = {}
with torch.no_grad():
    for lab, name in MODELS:
        preds[lab] = torch.sigmoid(load(name).predict(x).float())
    z = load("dual_cnxf_fovd65e80m20p0_sw_sdf_sa_swa", "dual_cnxf_sw_sdf_sa_swa")
    za = z.a.predict(x)
    gw, gu, _, _ = z._fov_grids(za, x)
    pT = torch.sigmoid(F.interpolate(za.float(), size=(384, 384), mode="bilinear", align_corners=False))
    sal = fv._blur(F.max_pool2d(pT, 65, stride=1, padding=32), 17)[:, 0]     # same steps as fovea_grids, for the printed magnification
    found = (pT > 0.5).flatten(1).any(1)
    def mag(v):
        w = (v / v.amax(1, keepdim=True) > 0.5).float().mean(1)
        return torch.where(found, (0.8 / w).clamp(1, 2), torch.ones_like(w))
    M = torch.stack((mag(sal.amax(1)), mag(sal.amax(2))), 1)                 # horizontal, vertical
    preds["TGZ-Net (ours)"] = torch.sigmoid(z.predict(x).float())
    xw = warp(x, gw)

mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
img = lambda t: np.clip(t.permute(1, 2, 0).numpy() * std + mean, 0, 1)
cols = ["Input + GT", "Polyp-PVT+aug", "EMCAD-B2+aug", "Dual (no zoom)", "Zoomed CNN input", "TGZ-Net (ours)"]
plt.rcParams.update({"font.family": "serif", "font.weight": "bold"})
fig, ax = plt.subplots(len(FRAMES), len(cols), figsize=(7.16, 1.25 * len(FRAMES) + 0.2))
GTC = os.environ.get("GT_COLOUR", RED)
for i, (st, _, desc) in enumerate(FRAMES):
    gt = F.interpolate(torch.from_numpy(fulls[i]).float()[None, None], size=(384, 384), mode="nearest")[0, 0].numpy() > 0.5
    base = img(x[i])
    for j, c in enumerate(cols):
        a = ax[i, j]; a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
        if c == "Zoomed CNN input":
            a.imshow(img(xw[i]))
            g = gw[i].numpy()  # source coordinate of every zoomed pixel: its iso-lines are the original image's grid
            lv = np.linspace(-1, 1, 13)[1:-1]
            a.contour(g[..., 0], levels=lv, colors="white", linewidths=0.3, alpha=0.7, negative_linestyles="solid")
            a.contour(g[..., 1], levels=lv, colors="white", linewidths=0.3, alpha=0.7, negative_linestyles="solid")
            a.text(6, 30, f"{float(M[i, 0]):.2f}× by {float(M[i, 1]):.2f}×", color="white", fontsize=6.2, weight="bold",
                   bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.55, lw=0))
        else:
            a.imshow(base)
            if c == "Input + GT":
                a.contour(gt, levels=[0.5], colors=[GTC], linewidths=1.0)
            else:
                p = (F.interpolate(preds[c][i:i + 1], size=(384, 384), mode="bilinear")[0, 0].numpy() > 0.5)
                ov = np.zeros((384, 384, 4)); ov[p] = (0.059, 0.290, 0.588, 0.55)  # navy
                a.imshow(ov); a.contour(gt, levels=[0.5], colors=[GTC], linewidths=0.9)
                inter = (p & gt).sum(); d = 2 * inter / max(p.sum() + gt.sum(), 1)
                a.text(6, 370, f"Dice {d:.2f}", color="white", fontsize=6.5, weight="bold",
                       bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.6, lw=0))
        if i == 0:
            a.set_title(COL[c], fontsize=7, weight="bold", color="black")
        if j == 0:
            a.set_ylabel(desc, fontsize=6.4, weight="bold", color="black")
plt.subplots_adjust(wspace=0.03, hspace=0.05, left=0.075, right=0.995, top=0.93 if len(FRAMES) > 3 else 0.91, bottom=0.01)
out = f"{ROOT}/docs/figures/" + os.environ.get("OUT", "fig_qualitative")
fig.savefig(out + ".pdf", dpi=300); fig.savefig(out + ".png", dpi=300); print("saved fig_qualitative", [[round(v, 2) for v in m] for m in M.tolist()])
