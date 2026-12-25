"""One-column versions of the result figures for the 12-page paper. Same data, colours and helper functions as make_figures.py.
usage: python scripts/exp/make_figures_column.py   -> docs/figures/fig_{size,learning_curves,pareto}_column and fig_zoom_gain (pdf, png)
The three-row qualitative figure comes from: ROWS=0,2,3 OUT=fig_qualitative_rows python scripts/exp/make_qualitative.py"""
import json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import make_figures as G
from make_figures import ROOT, UA, UB, DUAL, PLAIN, DPLAIN, ZOOM, BASE, NAME, NAVY, RED, CHAR, INK, COL1, frames, mdice, save

plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.8, "axes.labelsize": 7.5, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.6})


def size():
    fig, a = plt.subplots(figsize=(COL1, 1.75))
    kv = G.kvasir_train_areas(); un = pd.concat(frames("A", DUAL, PLAIN, UA)[:1]).gt_area.values
    for v, c, n in ((kv, NAVY, f"Kvasir-SEG training\n({len(kv)} frames)"), (un, RED, f"Nine unseen sets\n({len(un)} frames)")):
        x = np.sort(v * 100); a.step(x, np.arange(1, len(x) + 1) / len(x), color=c, label=n, where="post")
    a.set_xscale("log"); a.set_xlim(0.1, 100); a.set_xlabel("Polyp area (% of the frame, logarithmic)"); a.set_ylabel("Cumulative fraction")
    a.legend(frameon=False, loc="upper left"); fig.tight_layout(pad=0.3); save(fig, "fig_size_column")


def curves():
    logs = [pd.DataFrame([json.loads(l) for l in open(f"{ROOT}/runs/A/{DUAL}_curves/seed{s}/train_log.jsonl") if '"tr_loss"' in l]) for s in range(3)]
    fig, ax = plt.subplots(1, 2, figsize=(COL1, 1.5)); ep = logs[0].epoch.values
    for a, (k, t) in zip(ax, (("loss", "Loss"), ("dice", "Dice"))):
        for pre, c, n in (("tr", NAVY, "Train"), ("val", RED, "Validation")):
            m = np.stack([d[f"{pre}_{k}"].values for d in logs]); a.plot(ep, m.mean(0), color=c, label=n, lw=1.2)
            a.fill_between(ep, m.mean(0) - m.std(0), m.mean(0) + m.std(0), color=c, alpha=0.18, lw=0)
        a.set_xlabel("Epoch"); a.set_title(t); a.set_xlim(0, ep.max())
    ax[0].legend(frameon=False); fig.tight_layout(pad=0.3); save(fig, "fig_learning_curves_column")


def pareto():
    B = G.bench(); AUG = {"polyp_pvt_sa_swa": "polyp_pvt", "plug_emcad_b2_sa_swa": "emcad_b2"}; inv = {v: k for k, v in AUG.items()}
    L = {"Polyp-PVT": (-6, 0, "right"), "EMCAD-B2": (6, 0, "left"), "PVT-CASCADE": (0, -8, "center"), "MEGANet": (-6, -3, "right"), "EMCAD-B0": (6, 3, "left"), "SegFormer-B0": (6, -4, "left")}
    fig, a = plt.subplots(figsize=(COL1, 2.15)); pt = {m: (B[AUG.get(m, m)]["params_M"], mdice(frames("A", m, PLAIN, UA), UA)[0]) for m in BASE}
    for m, (x, d) in pt.items():
        if m in AUG:
            a.plot([x, x], [pt[AUG[m]][1], d], color=CHAR, lw=0.7, zorder=2); a.scatter(x, d, s=36, facecolor="white", edgecolor=CHAR, linewidth=0.9, zorder=3); continue
        a.scatter(x, d, s=20, color=CHAR, edgecolor="white", linewidth=0.6, zorder=3); dx, dy, ha = L.get(NAME[m], (6, 0, "left"))
        a.annotate(NAME[m], (x, pt[inv[m]][1] if m in inv else d), xytext=(dx, dy), textcoords="offset points", fontsize=6.4, weight="normal", ha=ha, va="center")
    F = "plug_emcad_b2_sw_sdf_sa_swa"; x = B["emcad_b2"]["params_M"]; d = mdice(frames("A", F, PLAIN, UA), UA)[0]; print("EMCAD-B2, full training strategy", round(x, 2), round(d, 4))
    a.scatter(x, d, s=11, marker="^", color=RED, linewidth=0, zorder=5)  # small, so the ring of the same network 0.0027 below stays visible
    o = mdice(frames("A", DUAL, ZOOM, UA), UA)[0]; a.scatter(23.062, o, s=85, color=NAVY, edgecolor="white", linewidth=0.6, zorder=4, marker="*")
    a.annotate("TGZ-Net (ours)", (23.062, o), xytext=(0, 7), textcoords="offset points", fontsize=6.6, color=NAVY, weight="bold", ha="center")
    a.set_xlabel("Parameters (millions)"); a.set_ylabel("Mean Dice"); a.set_ylim(0.58, 0.87); a.set_xlim(0, 42)
    a.legend(handles=[Line2D([], [], ls="", marker="o", color=CHAR, ms=4.5, label="Standard augmentation"), Line2D([], [], ls="", marker="o", mfc="white", mec=CHAR, ms=4.5, label="Our augmentation"),
                      Line2D([], [], ls="", marker="^", color=RED, mew=0, ms=4, label="Full training strategy")],
             frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.32), fontsize=6.4)
    fig.tight_layout(pad=0.3); save(fig, "fig_pareto_column")


def gain():
    lab = ["<1%", "1–3%", "3–8%", "8–20%", ">20%"]; cut = lambda f: f.groupby(pd.cut(f.gt_area, [0, .01, .03, .08, .2, 1], labels=lab), observed=True).dice.mean().values
    fig = plt.figure(figsize=(COL1, 3.3), layout="constrained"); sf = fig.subfigures(2, 1, height_ratios=[1, 1.08]); a = sf[0].subplots(); base = frames("A", DUAL, DPLAIN, UA); x = np.arange(5); w = 0.26
    for i, (n, sub, c) in enumerate((("Whole frame enlarged 1.25×", ["asym_384_1.0_1.25_poe"], CHAR), ("Guided zoom without margin", ["fov_384_A9_aref0_dil1_poe"], RED), ("Guided zoom of TGZ-Net", ZOOM, NAVY))):
        g = np.array([cut(f) - cut(b) for f, b in zip(frames("A", DUAL, sub, UA), base)])
        a.bar(x + (i - 1) * w, g.mean(0), w - 0.03, yerr=g.std(0), color=c, label=n, error_kw=dict(lw=0.7, capsize=1.5, ecolor=INK))
    a.axhline(0, color=INK, lw=0.6); a.set_xticks(x, lab); a.set_xlabel("Polyp area (% of the frame)"); a.set_ylabel("Dice gain"); a.set_ylim(-0.007, 0.032)
    a.set_title("(a) Gain by polyp size (Protocol A)"); a.legend(frameon=False, loc="upper right"); a.grid(axis="x", visible=False); a = sf[1].subplots()
    M = [("polyp_pvt", "Polyp-PVT"), ("emcad_b2", "EMCAD-B2"), ("polyp_pvt_sa_swa", "Polyp-PVT (our augmentation)"), ("plug_emcad_b2_sa_swa", "EMCAD-B2 (our augmentation)"),
         ("plug_emcad_b2_x43_sw_sdf_sa_swa", "Truncated PVT-v2-B2"), ("plug_emcad_b2_cnxf_sw_sdf_sa_swa", "ConvNeXt-Femto")]; y = np.arange(6)[::-1]; w = 0.38
    for j, (P, S, c) in enumerate((("A", UA, NAVY), ("B", UB, RED))):
        d = [[mdice([z], S)[0] - mdice([b], S)[0] for z, b in zip(frames(P, m, ["fovself_384_0.0_2.0_d65k17"], S), frames(P, m, ["fovself_base_384"], S))] for m, _ in M]
        a.barh(y - (j - 0.5) * w, [np.mean(v) for v in d], w - 0.03, xerr=[np.std(v) for v in d], color=c, label=f"Protocol {P}", error_kw=dict(lw=0.7, capsize=1.5, ecolor=INK))
        print(P, [round(float(np.mean(v)), 4) for v in d])
    a.set_yticks(y, [n for _, n in M], fontsize=6.3); a.set_xlabel("Mean Dice gain"); a.set_title("(b) Gain on other trained networks", x=0.22); a.set_xlim(0, 0.0215)
    a.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.335)); a.grid(axis="y", visible=False); save(fig, "fig_zoom_gain")


if __name__ == "__main__":
    size(); curves(); pareto(); gain()
