"""Results-section figures (static PDF + PNG) from the per-image CSVs, train logs and benchmark lines.
usage: python scripts/exp/make_figures.py   -> docs/figures/fig_*.{pdf,png}
Every number is a 3-seed mean (error bars: std over seeds) at 384 test input."""
import ast, glob, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = f"{ROOT}/docs/figures"; os.makedirs(OUT, exist_ok=True)
UA = ["CVC-ClinicDB", "CVC-ColonDB", "ETIS-LaribPolypDB"] + [f"PolypGen-C{i}" for i in range(1, 7)]
UB = UA[1:]
FULL = {"CVC-ClinicDB": "CVC-ClinicDB", "CVC-ColonDB": "CVC-ColonDB", "ETIS-LaribPolypDB": "ETIS-LaribPolypDB",
        **{f"PolypGen-C{i}": f"PolypGen\nCenter {i}" for i in range(1, 7)}}
DUAL = "dual_cnxf_sw_sdf_sa_swa"
FINAL = os.environ.get("FINAL_TAG", "eval_full_s384_extpoe")  # directory of the final model's evaluation (final fusion)
PLAIN, ZOOM = ["eval_full_s384", "eval_s384", "fovself_base_384"], [FINAL]
DPLAIN = ["eval_full_s384_poe"]  # the dual network without zoom, same fusion rule as TGZ-Net
NAME = {"unet": "UNet", "unetpp": "UNet++", "pranet": "PraNet", "polyp_pvt": "Polyp-PVT", "pvt_cascade": "PVT-CASCADE",
        "emcad_b0": "EMCAD-B0", "emcad_b2": "EMCAD-B2", "meganet": "MEGANet", "cfanet": "CFANet", "segformer_b0": "SegFormer-B0",
        "polyp_pvt_sa_swa": "Polyp-PVT (our augmentation)", "plug_emcad_b2_sa_swa": "EMCAD-B2 (our augmentation)"}
BASE = list(NAME)
# one theme for the whole paper: dark blue (ours / train / Protocol A), red (validation / main comparison / Protocol B),
# charcoal (other baselines and controls). All text black.
NAVY, RED, CHAR = "#0f4a96", "#d62f30", "#4a4a4a"
BLUE, ORANGE, AQUA, GREY = NAVY, RED, RED, CHAR
TR, VAL = NAVY, RED
INK, INK2 = "#000000", "#000000"
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.axisbelow": True, "font.weight": "bold", "axes.titlesize": 9,
                     "axes.titleweight": "bold", "axes.labelsize": 8.5, "axes.labelweight": "bold",
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
                     "lines.linewidth": 1.5, "savefig.dpi": 300, "pdf.fonttype": 42})
COL1, COL2 = 3.5, 7.16  # IEEE column / page width (in)


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight")
    plt.close(fig); print("saved", name)


def frames(P, model, sub, sets):
    out = []
    for s in (0, 1, 2):
        run = f"{ROOT}/runs/{P}/{model}/seed{s}"
        subs = [sub] if isinstance(sub, str) else sub
        d = next((f"{run}/{x}" for x in subs if all(os.path.exists(f"{run}/{x}/{u}.csv") for u in sets)), None)
        if d is None:
            return None
        out.append(pd.concat([pd.read_csv(f"{d}/{u}.csv").assign(set=u) for u in sets]).query("not gt_empty"))
    return out


def mdice(fr, sets, col="dice"):
    v = [np.mean([f[f.set == u][col].mean() for u in sets]) for f in fr]
    return float(np.mean(v)), float(np.std(v))


# ---------------------------------------------------------------- Fig. A: learning curves
def fig_curves():
    logs = []
    for s in (0, 1, 2):
        p = f"{ROOT}/runs/A/{DUAL}_curves/seed{s}/train_log.jsonl"
        if os.path.exists(p):
            r = [json.loads(l) for l in open(p) if '"tr_loss"' in l]
            if len(r) >= 100:
                logs.append(pd.DataFrame(r))
    if not logs:
        print("skip curves (runs not finished)"); return
    fig, ax = plt.subplots(1, 3, figsize=(COL2, 2.0))
    for a, (k, lab) in zip(ax, (("loss", "Loss"), ("dice", "Dice"), ("iou", "Intersection over union"))):
        for pre, c, nm in (("tr", TR, "Train"), ("val", VAL, "Validation")):
            m = np.stack([d[f"{pre}_{k}"].values for d in logs]); ep = logs[0].epoch.values
            a.plot(ep, m.mean(0), color=c, label=nm)
            if len(logs) > 1:
                a.fill_between(ep, m.mean(0) - m.std(0), m.mean(0) + m.std(0), color=c, alpha=0.18, lw=0)
        a.set_xlabel("Epoch"); a.set_title(lab); a.set_xlim(0, ep.max())
    ax[0].legend(frameon=False)
    fig.tight_layout(); save(fig, "fig_learning_curves")


# ---------------------------------------------------------------- Fig. B: accuracy vs params / latency
def bench():
    B = {}
    for f in ("bench_final.out", "q94.out", "q115_bench.out"):
        p = f"{ROOT}/runs/queues/{f}"
        if os.path.exists(p):
            for l in open(p):
                if l.startswith("BENCH"):
                    d = ast.literal_eval(l[6:].strip()); B.setdefault(d["model"], d)
    return B


OFFL = {"Polyp-PVT": (-4, -6, "right"), "EMCAD-B2": (-4, 3, "right"), "PVT-CASCADE": (4, -7), "PraNet": (4, -3), "UNet": (4, 1), "UNet++": (4, -7)}
OFFB = {"Polyp-PVT+aug": (-4, 0, "right"), "Polyp-PVT": (-4, -9, "right"), "PraNet": (4, 2), "MEGANet": (-4, 2, "right")}
OFF = {"EMCAD-B2+aug": (4, 3), "Polyp-PVT+aug": (-4, -9, "right"), "EMCAD-B2": (4, 2), "Polyp-PVT": (-4, -8, "right"),
       "PVT-CASCADE": (4, -7), "MEGANet": (4, 2), "PraNet": (4, -7), "CFANet": (4, -3), "EMCAD-B0": (4, -3),
       "SegFormer-B0": (4, -3), "UNet": (4, -3), "UNet++": (4, -3)}


POS = {  # hand-placed labels (data coords) with leader lines for the crowded 0.80-0.83 cluster
    ("A", "EMCAD-B2+aug"): (30, 0.836, "left"), ("A", "Polyp-PVT+aug"): (21.5, 0.817, "right"),
    ("A", "EMCAD-B2"): (30, 0.812, "left"), ("A", "Polyp-PVT"): (21.5, 0.795, "right"),
    ("B", "EMCAD-B2+aug"): (30, 0.840, "left"), ("B", "Polyp-PVT+aug"): (21.5, 0.822, "right"),
    ("B", "EMCAD-B2"): (30, 0.824, "left"), ("B", "Polyp-PVT"): (21.5, 0.802, "right"),
    ("B", "PVT-CASCADE"): (33, 0.796, "left"), ("B", "MEGANet"): (21.5, 0.735, "right"),
    ("B", "PraNet"): (34, 0.776, "left"), ("B", "CFANet"): (29, 0.742, "left"),
    ("L", "EMCAD-B2"): (12.5, 0.818, "left"), ("L", "Polyp-PVT"): (12.5, 0.803, "left"),
    ("L", "PVT-CASCADE"): (12.5, 0.788, "left"), ("L", "UNet"): (13, 0.616, "left"), ("L", "UNet++"): (13, 0.594, "left")}


def lab(a, n, x, y, ours=False, table=None, panel=None):
    if (panel, n) in POS:
        tx, ty, ha = POS[(panel, n)]
        a.annotate(n, (x, y), xytext=(tx, ty), textcoords="data", fontsize=6.3, color=INK, ha=ha, va="center",
                   arrowprops=dict(arrowstyle="-", color="#7a7a7a", lw=0.5, shrinkA=1, shrinkB=2)); return
    if ours:
        left = panel in ("A", "B")
        a.annotate(n, (x, y), xytext=(0, 6) if left else (6, 4), textcoords="offset points", fontsize=7.2, color=NAVY,
                   weight="bold", ha="center" if left else "left"); return
    o = (table or OFF).get(n, OFF.get(n, (4, -3))); a.annotate(n, (x, y), xytext=o[:2], textcoords="offset points", fontsize=6.3, color=INK,
                                         ha=o[2] if len(o) > 2 else "left")


def fig_pareto():
    """Filled circle: standard augmentation; hollow circle (joined by a thin line): the same network re-trained with
    our augmentation. Each architecture is labelled once, next to its better point."""
    LBL = 6.2  # one size for every model label; only TGZ-Net is bold
    B = bench(); bmap = {"polyp_pvt_sa_swa": "polyp_pvt", "plug_emcad_b2_sa_swa": "emcad_b2"}
    AUG = {"polyp_pvt_sa_swa": "polyp_pvt", "plug_emcad_b2_sa_swa": "emcad_b2"}
    # label offsets in points (dx, dy, horizontal alignment), per panel
    L = {"A": {"Polyp-PVT": (-6, 0, "right"), "EMCAD-B2": (6, 4, "left"), "PVT-CASCADE": (6, -2, "left"),
               "EMCAD-B0": (6, 0, "left"), "SegFormer-B0": (6, -3, "left"), "MEGANet": (-6, -5, "right"),
               "PraNet": (6, 0, "left"), "CFANet": (6, 0, "left"), "UNet": (6, 0, "left"), "UNet++": (6, 0, "left")},
         "B": {"Polyp-PVT": (-6, 0, "right"), "EMCAD-B2": (6, 4, "left"), "PVT-CASCADE": (6, -4, "left"),
               "EMCAD-B0": (6, 2, "left"), "SegFormer-B0": (6, -4, "left"), "MEGANet": (14, -26, "left"),
               "PraNet": (6, 3, "left"), "CFANet": (-6, -6, "right"), "UNet": (6, 0, "left"), "UNet++": (6, 0, "left")},
         "L": {"Polyp-PVT": (0, 17, "center"), "EMCAD-B2": (6, -1, "left"), "PVT-CASCADE": (6, -1, "left"),
               "EMCAD-B0": (6, 2, "left"), "SegFormer-B0": (6, -5, "left"), "PraNet": (6, -2, "left"),
               "MEGANet$^\\dagger$": (6, 0, "left"), "CFANet": (6, 0, "left"), "UNet": (6, 4, "left"), "UNet++": (6, -4, "left")}}
    fig, ax = plt.subplots(1, 3, figsize=(COL2, 3.0))
    lat = {}
    for k, (P, sets) in enumerate((("A", UA), ("B", UB))):
        a, pts = ax[k], {}
        for m in BASE:
            fr = frames(P, m, PLAIN, sets)
            if fr is not None:
                pts[m] = (B.get(bmap.get(m, m), {}).get("params_M"), mdice(fr, sets)[0], B.get(bmap.get(m, m), {}).get("graph_ms_fp32"))
        for m, (pm, d, l) in pts.items():
            if m in AUG:
                po, do_, _ = pts[AUG[m]]
                a.plot([po, pm], [do_, d], color=CHAR, lw=0.7, zorder=2)
                a.scatter(pm, d, s=26, facecolor="white", edgecolor=CHAR, linewidth=1.1, zorder=3)
                continue
            a.scatter(pm, d, s=22, color=CHAR, edgecolor="white", linewidth=0.6, zorder=3)
            n = NAME[m]; best = max(d, pts.get({v: k2 for k2, v in AUG.items()}.get(m, ""), (0, 0))[1])
            dx, dy, ha = L[P][n]
            a.annotate(n, (pm, best), xytext=(dx, dy), textcoords="offset points", fontsize=LBL, color=INK, weight="normal", ha=ha, va="center",
                       arrowprops=dict(arrowstyle="-", color=CHAR, lw=0.5, shrinkA=0, shrinkB=2) if (P, n) == ("B", "MEGANet") else None)
            if P == "A":
                lat[n] = (l, best, d)
        fr = frames(P, DUAL, ZOOM, sets); od = mdice(fr, sets)[0]
        a.scatter(23.062, od, s=90, color=NAVY, edgecolor="white", linewidth=0.6, zorder=4, marker="*")
        a.annotate("TGZ-Net (ours)", (23.062, od), xytext=(0, 7), textcoords="offset points", fontsize=LBL, color=NAVY,
                   weight="bold", ha="center")
        if P == "A":
            lat["TGZ-Net (ours)"] = (B.get("dual_cnxf_fovd65e80m20p0_sw_sdf_sa_swa", {}).get("graph_ms_fp32"), od, od)
        a.set_xlabel("Parameters (millions)"); a.set_ylabel("Mean Dice" if k == 0 else "")
        a.set_title(f"Protocol {P}: {'nine' if P == 'A' else 'eight'} unseen sets")
        a.set_ylim(0.58, 0.87); a.set_xlim(0, 42)
    a = ax[2]
    for n, (l, d, std) in lat.items():  # d = better point (labelled), std = standard augmentation
        if l is None:
            continue
        o = n.startswith("TGZ")
        a.scatter(l, std, s=90 if o else 22, color=NAVY if o else CHAR, marker="*" if o else "o", edgecolor="white", linewidth=0.6, zorder=4 if o else 3)
        if d > std:
            a.plot([l, l], [std, d], color=CHAR, lw=0.7, zorder=2); a.scatter(l, d, s=26, facecolor="white", edgecolor=CHAR, linewidth=1.1, zorder=3)
        if o:
            a.annotate(n, (l, d), xytext=(6, 1), textcoords="offset points", fontsize=LBL, color=NAVY, weight="bold", ha="left", va="center")
        else:
            n2 = n + ("$^\\dagger$" if n == "MEGANet" else ""); dx, dy, ha = L["L"][n2]
            a.annotate(n2, (l, d), xytext=(dx, dy), textcoords="offset points", fontsize=LBL, color=INK, weight="normal", ha=ha, va="center",
                       arrowprops=dict(arrowstyle="-", color=CHAR, lw=0.5, shrinkA=0, shrinkB=3) if n == "Polyp-PVT" else None)
    a.set_xlabel("Latency per frame (milliseconds)"); a.set_title("Protocol A: accuracy and latency")
    a.set_ylim(0.58, 0.87); a.set_xlim(0, 25)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="o", color=CHAR, ms=5, label="Standard augmentation"),
         Line2D([], [], ls="", marker="o", mfc="white", mec=CHAR, ms=5, label="Retrained with our augmentation"),
         Line2D([], [], ls="", marker="*", color=NAVY, ms=9, label="TGZ-Net (ours)")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.07), fontsize=7.2)
    fig.tight_layout(); save(fig, "fig_pareto")


# ---------------------------------------------------------------- Fig. C: size shift + gain by size
def kvasir_train_areas():
    S = json.load(open(f"{ROOT}/splits/protocol_A.json"))
    out = []
    for p in S["train"]:
        m = p[1] if isinstance(p, (list, tuple)) else p["mask"]
        a = np.array(Image.open(f"{ROOT}/data/raw/{m}").convert("L")) > 127
        out.append(a.mean())
    return np.array(out)


def fig_size():
    bins = [0, 0.01, 0.03, 0.08, 0.2, 1]; lab = ["<1%", "1–3%", "3–8%", "8–20%", ">20%"]
    fig, ax = plt.subplots(1, 2, figsize=(COL2, 2.6), gridspec_kw=dict(width_ratios=[1, 1.15]))
    a = ax[0]
    kv = kvasir_train_areas()
    un = pd.concat(frames("A", DUAL, PLAIN, UA)[:1]).gt_area.values
    for v, c, n in ((kv, BLUE, f"Kvasir-SEG training\n({len(kv)} frames)"), (un, ORANGE, f"Nine unseen sets\n({len(un)} frames)")):
        x = np.sort(v * 100); a.step(x, np.arange(1, len(x) + 1) / len(x), color=c, label=n, where="post")
    a.set_xscale("log"); a.set_xlim(0.1, 100); a.set_xlabel("Polyp area (% of the frame, logarithmic)"); a.set_ylabel("Cumulative fraction")
    a.set_title("(a) Polyp size in training and unseen data"); a.legend(frameon=False, loc="upper left", fontsize=6.6)
    a = ax[1]
    base = frames("A", DUAL, DPLAIN, UA)
    V = [("Whole-frame enlargement 1.25× (+56% compute)", ["asym_384_1.0_1.25_poe"], GREY),
         ("Guided zoom, no margin", ["fov_384_A9_aref0_dil1_poe"], ORANGE), ("TGZ-Net guided zoom (no extra compute)", ZOOM, BLUE)]
    w, x = 0.26, np.arange(len(lab))
    for i, (n, sub, c) in enumerate(V):
        fr = frames("A", DUAL, sub, UA)
        g = np.array([[(f.groupby(pd.cut(f.gt_area, bins, labels=lab), observed=True).dice.mean()
                        - b.groupby(pd.cut(b.gt_area, bins, labels=lab), observed=True).dice.mean()).values]
                      for f, b in zip(fr, base)])[:, 0]
        a.bar(x + (i - 1) * w, g.mean(0), w - 0.03, yerr=g.std(0), color=c, label=n, error_kw=dict(lw=0.7, capsize=1.5, ecolor=INK))
    a.axhline(0, color=INK, lw=0.6); a.set_xticks(x, lab); a.set_xlabel("Polyp area (% of the frame)")
    a.set_ylabel("Dice gain"); a.set_title("(b) Gain by polyp size (Protocol A)")
    a.set_ylim(-0.008, 0.042); a.legend(frameon=False, loc="upper right", fontsize=6.6); a.grid(axis="x", visible=False)
    fig.tight_layout(); save(fig, "fig_size")


# ---------------------------------------------------------------- Fig. D: generality + direction
def fig_generality():
    M = [("polyp_pvt", "Polyp-PVT"), ("emcad_b2", "EMCAD-B2"), ("polyp_pvt_sa_swa", "Polyp-PVT\n(our augmentation)"),
         ("plug_emcad_b2_sa_swa", "EMCAD-B2\n(our augmentation)"), ("plug_emcad_b2_x43_sw_sdf_sa_swa", "Truncated\nPVT-v2-B2"),
         ("plug_emcad_b2_cnxf_sw_sdf_sa_swa", "ConvNeXt-Femto")]
    fig, ax = plt.subplots(1, 2, figsize=(COL2, 2.6), gridspec_kw=dict(width_ratios=[1, 1]))
    a = ax[0]; y = np.arange(len(M))[::-1]; w = 0.38
    for j, (P, sets, c) in enumerate((("A", UA, BLUE), ("B", UB, AQUA))):
        g, e = [], []
        for m, _ in M:
            b, z = frames(P, m, ["fovself_base_384"], sets), frames(P, m, ["fovself_384_0.0_2.0_d65k17"], sets)
            if b is None or z is None:
                g.append(np.nan); e.append(0); continue
            d = [mdice([zz], sets)[0] - mdice([bb], sets)[0] for zz, bb in zip(z, b)]
            g.append(np.mean(d)); e.append(np.std(d))
        a.barh(y - (j - 0.5) * w, g, w - 0.03, xerr=e, color=c, label=f"Protocol {P}", error_kw=dict(lw=0.7, capsize=1.5, ecolor=INK))
    a.set_yticks(y, [n.replace("\n", " ") for _, n in M], fontsize=6.6); a.set_xlabel("Mean Dice gain")
    a.set_title("(a) Guided zoom added to other networks"); a.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.20)); a.set_xlim(0, 0.024); a.axvline(0, color=INK, lw=0.6)
    a.grid(axis="y", visible=False)
    a = ax[1]
    R = [("No zoom", DPLAIN, GREY), ("Convolutional guides,\ntransformer zoomed", ["eval_full_s384_extbapoe"], GREY),
         ("Transformer guides,\nboth zoomed", ["eval_full_s384_extbothpoe"], GREY),
         ("Transformer guides,\nconvolutional zoomed\n(TGZ-Net)", ZOOM, BLUE)]
    for i, (n, sub, c) in enumerate(R):
        m, s = mdice(frames("A", DUAL, sub, UA), UA)
        a.barh(i, m, 0.62, xerr=s, color=c, error_kw=dict(lw=0.7, capsize=1.5, ecolor=INK))
        a.text(m + s + 0.0003, i, f"{m:.4f}", va="center", fontsize=7, color=INK)
    a.set_yticks(range(len(R)), [n for n, _, _ in R], fontsize=6.6); a.set_xlim(0.828, 0.8435)
    a.set_xlabel("Mean Dice (Protocol A)"); a.set_title("(b) Which branch guides, which is zoomed"); a.grid(axis="y", visible=False)
    fig.tight_layout(); save(fig, "fig_generality_direction")


# ---------------------------------------------------------------- Fig. E: sensitivity
def fig_sensitivity():
    F_ = "eval_full_s384_extpoe"
    S = [("Largest share of the axis", [("0.7", "fov_384_A9_aref0_fill0.7_poe"), ("0.8*", F_), ("0.9", "fov_384_A9_aref0_fill0.9_poe")]),
         ("Margin (pixels)", [("33", "fov_384_A9_aref0_dil33_poe"), ("65*", F_), ("97", "fov_384_A9_aref0_dil97_poe")]),
         ("Maximum magnification", [("1.5", "fov_384_A9_aref0_mmax1.5_poe"), ("2.0*", F_), ("2.5", "fov_384_A9_aref0_mmax2.5_poe")])]
    off = mdice(frames("A", DUAL, "fov_384_A9_off_poe", UA), UA)[0]
    fig, ax = plt.subplots(1, 3, figsize=(COL2, 2.3), sharey=True)
    for a, (nm, L) in zip(ax, S):
        v = [mdice(frames("A", DUAL, d, UA), UA) for _, d in L]
        a.errorbar(range(len(L)), [m for m, _ in v], yerr=[s for _, s in v], color=BLUE, marker="o", ms=4, capsize=2, lw=1.2)
        a.axhline(off, color=RED, ls="--", lw=1.0); a.set_xticks(range(len(L)), [l for l, _ in L]); a.set_xlabel(nm)
        a.set_xlim(-0.4, len(L) - 0.6)
    ax[0].set_ylabel("Mean Dice"); ax[-1].text(2.5, off + 0.0003, f"No zoom ({off:.4f})", fontsize=7, color=RED, ha="right")
    fig.tight_layout(); save(fig, "fig_sensitivity")


# ---------------------------------------------------------------- Fig. F: per-centre
def fig_centres():
    R = [("Polyp-PVT (our augmentation)", "polyp_pvt_sa_swa", PLAIN, GREY), ("EMCAD-B2 (our augmentation)", "plug_emcad_b2_sa_swa", PLAIN, ORANGE),
         ("TGZ-Net (ours)", DUAL, ZOOM, BLUE)]
    fig, a = plt.subplots(figsize=(COL2, 2.4)); x = np.arange(len(UA)); w = 0.27
    for i, (n, m, sub, c) in enumerate(R):
        fr = frames("A", m, sub, UA)
        v = np.array([[f[f.set == u].dice.mean() for u in UA] for f in fr])
        a.bar(x + (i - 1) * w, v.mean(0), w - 0.03, yerr=v.std(0), color=c, label=n, error_kw=dict(lw=0.6, capsize=1.2, ecolor=INK))
    a.set_xticks(x, [FULL[u].replace("-", "-\n", 1) if u.startswith(("CVC", "ETIS")) else FULL[u] for u in UA], fontsize=6.8)
    a.set_ylim(0.65, 0.95); a.set_ylabel("Mean Dice (Protocol A)")
    a.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15)); a.grid(axis="x", visible=False)
    fig.tight_layout(); save(fig, "fig_per_centre")


if __name__ == "__main__":
    for f in (fig_curves, fig_pareto, fig_size, fig_generality, fig_sensitivity, fig_centres):
        try:
            f()
        except Exception as e:
            import traceback; traceback.print_exc(); print("FAILED", f.__name__, e)
