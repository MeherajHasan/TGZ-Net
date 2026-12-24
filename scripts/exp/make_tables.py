"""Build the paper's draft tables (markdown) from per-image CSVs. A cell stays EMPTY unless all 3 seeds exist at 384.
usage: python scripts/exp/make_tables.py > tables.md"""
import os
import numpy as np, pandas as pd

from run_data import ROOT, UA, UB, SHORT, PARAMS, NAME, BASE, DUAL, LORA, PLAIN, DPLAIN, ZOOM, per_seed, stat


def row(P, name, model, sub, params, sets):
    fr = per_seed(P, model, sub, sets)
    return f"| {name} | {params} | {stat(fr, sets)} | {stat(fr, sets, 'iou')} | {stat(fr, sets, small=True)} |"


print("# Draft paper tables (auto-built; empty cell = run/eval not finished; all cells: 3 seeds, 384 test input)\n")
for P, sets, title in (("A", UA, "Table 1. Protocol A (train Kvasir; 9 unseen centres)"),
                       ("B", UB, "Table 2. Protocol B (train Kvasir + ClinicDB; 8 unseen centres)")):
    print(f"## {title}\n\n| Model | Parameters (millions) | Mean Dice | Mean IoU | Dice, polyps < 1% of the frame |\n|---|---|---|---|---|")
    for m in BASE:
        print(row(P, NAME[m], m, PLAIN, PARAMS[m], sets))
    print(row(P, "**TGZ-Net (ours)**", DUAL, ZOOM, 23.06, sets))
    print()

print("## Table 3. Ablation ladder (Protocol A, 384, 3 seeds)\n\n| Row | Parameters (millions) | Mean Dice | Mean IoU | Dice, polyps < 1% of the frame |\n|---|---|---|---|---|")
L = [("Truncated PVT-v2-B2 alone", "plug_emcad_b2_x43_sw_sdf_sa_swa", PLAIN, 17.25),
     ("ConvNeXt-Femto alone", "plug_emcad_b2_cnxf_sw_sdf_sa_swa", PLAIN, 5.82),
     ("Dual network (truncated PVT-v2-B2 + ConvNeXt-Femto)", DUAL, DPLAIN, 23.06),
     ("+ transformer-guided zoom (TGZ-Net, final)", DUAL, ZOOM, 23.06),
     ("Dual network with a shared decoder and paradigm-specific low-rank adapters", LORA, DPLAIN, 22.50),
     ("Shared decoder with paradigm-specific low-rank adapters + transformer-guided zoom", LORA, ["eval_full_s384_extpoe"], 22.50),
     ("Inside TGZ-Net: transformer branch output only", DUAL, ["eval_full_s384_bra_only"], 23.06),
     ("Inside TGZ-Net: convolutional branch output only", DUAL, ["eval_full_s384_brb_only"], 23.06),
     ("Inside TGZ-Net: convolutional branch with the zoom only", DUAL, ["eval_full_s384_extbz_only"], 23.06)]
for n, m, sub, pr in L:
    print(row("A", n, m, sub, pr, UA))
print()

print("## Table 4. Where and how to zoom (Protocol A, 384, 3 seeds, product-of-experts fusion; reference-area, margin and "
      "magnification settings are in the sensitivity figure)\n\n| Variant | Extra compute, convolutional branch | Mean Dice | "
      "Dice, polyps < 1% of the frame |\n|---|---|---|---|")
V = [("No zoom (dual network)", "fov_384_A9_off_poe", "0"),
     ("Whole-image zoom, convolutional input 1.25×", "asym_384_1.0_1.25_poe", "+56%"),
     ("Whole-image zoom, convolutional input 1.5×", "asym_384_1.0_1.5_poe", "+125%"),
     ("**Transformer-guided zoom at inference (TGZ-Net)**", "eval_full_s384_extpoe", "**0**"),
     ("Reversed: convolutional branch guides, transformer zoomed", "eval_full_s384_extbapoe", "0"),
     ("Transformer guides, both branches zoomed", "eval_full_s384_extbothpoe", "second transformer pass")]
for n, sub, fl in V:
    fr = per_seed("A", DUAL, sub, UA)
    print(f"| {n} | {fl} | {stat(fr, UA)} | {stat(fr, UA, small=True)} |")
for n, mdl in (("Zoom also in training, every frame*", "dual_cnxf_fovd65a05_sw_sdf_sa_swa"),
               ("Zoom also in training, half the frames*", "dual_cnxf_fovd65a05p50_sw_sdf_sa_swa"),
               ("Convolutional branch fine-tuned with zoom (transformer frozen)", "dual_cnxf_fovd65e80m20p50_fza_uw_sw_sdf_sa_swa")):
    fr = per_seed("A", mdl, ["eval_full_s384_poe"], UA)
    print(f"| {n} | 0 | {stat(fr, UA)} | {stat(fr, UA, small=True)} |")
fr = per_seed("A", DUAL, "fov_384_A9_default_poe", UA)
print(f"\n*Reference area 0.05. Zoom at inference only with the same setting: {stat(fr, UA)} (sensitivity figure).\n")

print("## Table 5. Dice by polyp size (Protocol A, 9 centres pooled, 3 seeds)\n")
bins = [0, 0.01, 0.03, 0.08, 0.2, 1]; lab = ["<1%", "1-3%", "3-8%", "8-20%", ">20%"]
print("| Model | " + " | ".join(lab) + " |\n|---|" + "---|" * len(lab))
for n, sub in (("Dual network (no zoom)", DPLAIN), ("Dual network, whole-image zoom 1.25×", ["asym_384_1.0_1.25_poe"]), ("TGZ-Net (ours)", ZOOM)):
    fr = per_seed("A", DUAL, sub, UA)
    if fr is None:
        print(f"| {n} |" + " |" * len(lab)); continue
    f = pd.concat(fr); c = pd.cut(f.gt_area, bins, labels=lab)
    print(f"| {n} | " + " | ".join(f"{v:.4f}" for v in f.groupby(c, observed=True).dice.mean()) + " |")
f = pd.concat(per_seed("A", DUAL, DPLAIN, UA)); n = pd.cut(f.gt_area, bins, labels=lab).value_counts().sort_index() // 3
print("| frames per seed | " + " | ".join(str(int(x)) for x in n) + " |\n")

print("## Table 6. Per-centre Dice (Protocol A, 384, 3-seed mean)\n")
print("| Model | " + " | ".join(SHORT[u] for u in UA) + " |\n|---|" + "---|" * len(UA))
for n, m, sub in (("Polyp-PVT (our augmentation)", "polyp_pvt_sa_swa", PLAIN), ("EMCAD-B2 (our augmentation)", "plug_emcad_b2_sa_swa", PLAIN),
                  ("Dual network (no zoom)", DUAL, DPLAIN), ("TGZ-Net (ours)", DUAL, ZOOM)):
    fr = per_seed("A", m, sub, UA)
    cells = [""] * len(UA) if fr is None else [f"{np.mean([f[f.set == u].dice.mean() for f in fr]):.4f}" for u in UA]
    print(f"| {n} | " + " | ".join(cells) + " |")
print()

print("## Table 7. Zoom on other models (self-guided, Protocol A, 384, 3 seeds; final setting)\n")
print("| Model | No zoom | With zoom | Gain |\n|---|---|---|---|")
for n, m in (("Polyp-PVT", "polyp_pvt"), ("EMCAD-B2", "emcad_b2"), ("Polyp-PVT (our augmentation)", "polyp_pvt_sa_swa"),
             ("EMCAD-B2 (our augmentation)", "plug_emcad_b2_sa_swa"), ("Truncated PVT-v2-B2", "plug_emcad_b2_x43_sw_sdf_sa_swa"),
             ("ConvNeXt-Femto", "plug_emcad_b2_cnxf_sw_sdf_sa_swa")):
    a = per_seed("A", m, PLAIN, UA); z = per_seed("A", m, ["fovself_384_0.0_2.0_d65k17"], UA)
    g = "" if a is None or z is None else f"{np.mean([np.mean([zz[zz.set == u].dice.mean() for u in UA]) - np.mean([aa[aa.set == u].dice.mean() for u in UA]) for aa, zz in zip(a, z)]):+.4f}"
    print(f"| {n} | {stat(a, UA)} | {stat(z, UA)} | {g} |")
print()
print("## Table 8. Efficiency (batch 1, RTX 4070 SUPER, 384 input)\n\n| Model | Params (M) | GMACs | Latency fp32 (ms) | Latency bf16 (ms) |\n|---|---|---|---|---|")
import ast
B = {}
for q in ("bench_final.out", "q94.out", "q115_bench.out"):
    q = f"{ROOT}/runs/queues/{q}"
    for l in open(q) if os.path.exists(q) else ():
        if l.startswith("BENCH"):
            d = ast.literal_eval(l[6:].strip()); B.setdefault(d["model"], d)
for m in [b for b in BASE if not b.endswith("sa_swa")] + ["plug_emcad_b2_x43_sw_sdf_sa_swa", DUAL, LORA, "dual_cnxf_fovd65e80m20p0_sw_sdf_sa_swa"]:
    d = B.get(m, {}); nm = {"plug_emcad_b2_x43_sw_sdf_sa_swa": "Truncated PVT-v2-B2", DUAL: "Dual network (no zoom)",
                            LORA: "Dual network, shared decoder with paradigm-specific low-rank adapters",
                            "dual_cnxf_fovd65e80m20p0_sw_sdf_sa_swa": "**TGZ-Net (ours)**"}.get(m, NAME.get(m, m))
    print(f"| {nm} | {d.get('params_M', PARAMS.get(m, 23.06))} | {d.get('gmacs', '')} | {d.get('graph_ms_fp32', '')} | {d.get('graph_ms_bf16', '')} |")

print("\n## Table 9. Paired per-image Wilcoxon test, TGZ-Net vs each model (Protocol A; largest p over the 3 seed pairs)\n")
from scipy.stats import wilcoxon
print("| Compared with | mean Dice gain | max p |\n|---|---|---|")
ours = per_seed("A", DUAL, ZOOM, UA)
for n, m, sub in [(NAME[b], b, PLAIN) for b in BASE] + [("Dual network (no zoom)", DUAL, DPLAIN),
                                                       ("Dual network, whole-image zoom 1.25×", DUAL, ["asym_384_1.0_1.25_poe"]),
                                                       ("Dual network, shared decoder with paradigm-specific low-rank adapters", LORA, DPLAIN)]:
    o = per_seed("A", m, sub, UA)
    if o is None or ours is None:
        print(f"| {n} | | |"); continue
    gains, ps = [], []
    for a, b in zip(ours, o):
        j = a.merge(b, on=["set", "name"], suffixes=("_o", "_b"))
        gains.append((j.dice_o - j.dice_b).mean()); ps.append(wilcoxon(j.dice_o, j.dice_b).pvalue)
    print(f"| {n} | {np.mean(gains):+.4f} | {max(ps):.1e} |")

print("\n## Table 10. PraNet-toolbox metrics on the standard unseen sets (Protocol B = Kvasir + ClinicDB training, 384, 3 seeds)\n")
print("Toolbox Dice: min-max normalised map, mean over 256 thresholds. All frames of each set.\n")
TB = [("dice_tb", "toolbox Dice"), ("s_alpha", "structure measure"), ("e_mean", "mean enhanced-alignment measure"),
      ("wfm", "weighted F-measure"), ("mae", "mean absolute error")]
print("| Model | " + " | ".join(f"CVC-ColonDB {n}" for _, n in TB) + " | " + " | ".join(f"ETIS-LaribPolypDB {n}" for _, n in TB) + " |")
print("|---|" + "---|" * (2 * len(TB)))
def tb_row(n, m, sub):
    out = []
    for st in ("CVC-ColonDB", "ETIS-LaribPolypDB"):
        v = []
        for s in (0, 1, 2):
            run = f"{ROOT}/runs/B/{m}/seed{s}"
            d = next((f"{run}/{x}" for x in sub if os.path.exists(f"{run}/{x}/{st}.csv")), None)
            if d is None:
                return f"| {n} |" + " |" * (2 * len(TB))
            v.append(pd.read_csv(f"{d}/{st}.csv")[[c for c, _ in TB]].mean())
        v = pd.concat(v, axis=1).mean(1)
        out += [f"{v[c]:.3f}" for c, _ in TB]
    return f"| {n} | " + " | ".join(out) + " |"
for b in BASE:
    print(tb_row(NAME[b], b, PLAIN))
print(tb_row("**TGZ-Net (ours)**", DUAL, ["eval_full_s384_extpoe"]))
