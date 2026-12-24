"""Paste-ready LaTeX tables for the paper, built from the same per-image CSVs as make_tables.py (3 seeds, 384 test input).
usage: python scripts/exp/make_latex_tables.py   -> paper/ready/tables/*.tex (main tables) and paper/ready/tables/spare/*.tex
Tables use \\fitwidth{...}: shrink only if wider than the line (defined in paper/ready/preamble.tex).
Bold = best value of the column (after rounding, ties share the bold), whichever model it belongs to."""
import ast, contextlib, io, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("FUSE", "poe")
with contextlib.redirect_stdout(io.StringIO()):
    import make_tables as T
from make_tables import ROOT, UA, UB, SHORT, PARAMS, NAME, BASE, DUAL, LORA, PLAIN, DPLAIN, ZOOM, per_seed

OUT = f"{ROOT}/paper/ready/tables"
os.makedirs(f"{OUT}/spare", exist_ok=True)
SETS = {"A": UA, "B": UB}
OURS = r"\textbf{TGZ-Net (ours)}"
def read_bench():
    """All timings come from one session (bench_final.out). Until it exists: q94.out, and q115_bench.out for names that q94.out lacks."""
    B = {}
    for f in ("bench_final.out", "q94.out", "q115_bench.out"):
        p = f"{ROOT}/runs/queues/{f}"
        for l in open(p) if os.path.exists(p) else ():
            if l.startswith("BENCH"):
                d = ast.literal_eval(l[6:].strip()); B.setdefault(d["model"], d)
    return B


BENCH = read_bench()
FULL = "plug_emcad_b2_sw_sdf_sa_swa"  # strongest baseline with the full training strategy of TGZ-Net
PARTS = [("TGZ-Net without style perturbation", "dual_cnxf_sdf_sa_swa"), ("TGZ-Net without signed-distance head", "dual_cnxf_sw_sa_swa"),
         ("TGZ-Net without style perturbation and signed-distance head", "dual_cnxf_sa_swa")]
have = lambda P, m, sub: all(os.path.exists(f"{ROOT}/runs/{P}/{m}/seed{s}/{sub}/{u}.csv") for s in range(3) for u in SETS[P])
if have("A", FULL, "eval_full_s384") and have("B", FULL, "eval_full_s384"):
    BASE = BASE + [FULL]; NAME = {**NAME, FULL: "EMCAD-B2 (full training strategy)"}
R3 = (10, len(BASE))  # table rules: before the re-trained strong baselines and before our rows
BKEY = {"polyp_pvt_sa_swa": "polyp_pvt", "plug_emcad_b2_sa_swa": "emcad_b2", FULL: "emcad_b2", "OURS": "dual_cnxf_fovd65e80m20p0_sw_sdf_sa_swa",
        "plug_emcad_b2_x43_sw_sdf_sa_swa": "plug_emcad_b2_x43_sw_sdf_sa_swa", DUAL: DUAL, LORA: LORA}


def values(fr, sets, col="dice", small=False, every=False):
    """one value per seed: mean of per-set means over frames with a polyp (small: pooled frames below 1%)."""
    if small:
        return [f[f.gt_area < 0.01][col].mean() for f in fr]
    return [np.mean([f[f.set == u][col].mean() for u in sets]) for f in fr]


def bold(rows, col, best=max, dec=4):
    """rows: list of lists of (mean, std or None) or str; bold the best mean of a column."""
    b = best(round(r[col][0], dec) for r in rows if isinstance(r[col], tuple))
    for r in rows:
        if isinstance(r[col], tuple):
            m, s = r[col]
            t = f"{m:.{dec}f}"
            t = rf"\textbf{{{t}}}" if round(m, dec) == b else t
            r[col] = t + (rf"{{\tiny$\,\pm\,${s:.4f}}}" if s is not None else "")


def ms(v, std=True):
    return (float(np.mean(v)), float(np.std(v)) if std else None)


def write(name, body, spare=False):
    p = f"{OUT}/{'spare/' if spare else ''}{name}.tex"
    open(p, "w").write("% auto-built by scripts/exp/make_latex_tables.py, do not edit the numbers by hand\n" + body.strip() + "\n")
    print("wrote", os.path.relpath(p, ROOT))


def table(name, caption, label, spec, head, rows, note="", wide=False, spare=False, size="scriptsize", sep=3, rules=()):
    env = "table*" if wide else "table"
    lines = []
    for i, r in enumerate(rows):
        if i in rules:
            lines.append(r"\midrule")
        lines.append((r if isinstance(r, str) else " & ".join(r)) + r" \\")
    width = r"\textwidth" if wide else r"\columnwidth"
    nt = "\n" + rf"\par\vspace{{3pt}}\parbox{{{width}}}{{\scriptsize {note}}}" if note else ""
    write(name, rf"""\begin{{{env}}}[!t]
\centering
\caption{{{caption.rstrip('.')}}}\label{{{label}}}
\{size}
\setlength{{\tabcolsep}}{{{sep}pt}}
\fitwidth{{\begin{{tabular}}{{{spec}}}
\toprule
{head}
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}}}{nt}
\end{{{env}}}""", spare)


def st(*t):
    return r"\begin{tabular}[b]{@{}c@{}}" + r"\\".join(t) + r"\end{tabular}"


def job(a):
    P, m, sub, sets = a
    return per_seed(P, m, sub, sets)


def pval(a, b):
    ps, gain = [], []
    for x, y in zip(a, b):
        j = x.merge(y, on=["set", "name"], suffixes=("_o", "_b"))
        gain.append((j.dice_o - j.dice_b).mean()); ps.append(wilcoxon(j.dice_o, j.dice_b).pvalue)
    return np.mean(gain), max(ps)


def tex_p(p):
    if p < 1e-300:
        return r"$<10^{-300}$"
    e = int(np.floor(np.log10(p)))
    return rf"${p / 10 ** e:.1f}\times10^{{{e}}}$"


def main():
    ZT = [("No zoom (dual network)", DUAL, "fov_384_A9_off_poe", "0"),
          (r"Whole frame enlarged $1.25\times$, convolutional branch", DUAL, "asym_384_1.0_1.25_poe", r"$+56\%$"),
          (r"Whole frame enlarged $1.5\times$, convolutional branch", DUAL, "asym_384_1.0_1.5_poe", r"$+125\%$"),
          (r"\textbf{Transformer-guided zoom, inference only (TGZ-Net)}", DUAL, "eval_full_s384_extpoe", "0"),
          ("Magnification from the predicted polyp area, reference area 0.09", DUAL, "eval_full_s384_fovpoe", "0"),
          ("Convolutional branch guides, transformer branch zoomed", DUAL, "eval_full_s384_extbapoe", "0"),
          ("Transformer branch guides, both branches zoomed", DUAL, "eval_full_s384_extbothpoe", "second transformer pass"),
          (r"Zoom also in training, every frame$^{\mathrm{a}}$", "dual_cnxf_fovd65a05_sw_sdf_sa_swa", "eval_full_s384_poe", "0"),
          (r"Zoom also in training, half of the frames$^{\mathrm{a}}$", "dual_cnxf_fovd65a05p50_sw_sdf_sa_swa", "eval_full_s384_poe", "0"),
          ("Convolutional branch fine-tuned with the zoom", "dual_cnxf_fovd65e80m20p50_fza_uw_sw_sdf_sa_swa", "eval_full_s384_poe", "0"),
          (r"Scheme of SegMaR, truncated PVT-v2-B2$^{\mathrm{b}}$", "selfzoom_plug_emcad_b2_x43_sw_sdf_sa_swa", "eval_full_s384", "one network, two passes"),
          (r"Scheme of SegMaR, ConvNeXt-Femto$^{\mathrm{b}}$", "selfzoom_plug_emcad_b2_cnxf_sw_sdf_sa_swa", "eval_full_s384", "one network, two passes")]
    AB = [("Truncated PVT-v2-B2 branch alone", "plug_emcad_b2_x43_sw_sdf_sa_swa", PLAIN, 17.25),
          ("ConvNeXt-Femto branch alone", "plug_emcad_b2_cnxf_sw_sdf_sa_swa", PLAIN, 5.82),
          ("Dual network (both branches)", DUAL, DPLAIN, 23.06),
          (r"\textbf{Dual network + guided zoom (TGZ-Net)}", DUAL, ZOOM, 23.06),
          ("Dual network, shared decoder with low-rank adapters", LORA, DPLAIN, 22.50),
          ("Shared decoder with low-rank adapters + guided zoom", LORA, ["eval_full_s384_extpoe"], 22.50),
          ("TGZ-Net, transformer branch output", DUAL, ["eval_full_s384_bra_only"], 23.06),
          ("TGZ-Net, convolutional branch output without zoom", DUAL, ["eval_full_s384_brb_only"], 23.06),
          ("TGZ-Net, convolutional branch output with zoom", DUAL, ["eval_full_s384_extbz_only"], 23.06)]
    parts = [(n, m) for n, m in PARTS if have("A", m, "eval_full_s384_extpoe")]  # rows with all three seeds
    AB += [(n, m, ["eval_full_s384_extpoe"], 23.06) for n, m in parts]
    ladB = AB[:4] if have("B", AB[1][1], "eval_full_s384") else []
    GN = [("Polyp-PVT", "polyp_pvt"), ("EMCAD-B2", "emcad_b2"), ("Polyp-PVT (our augmentation)", "polyp_pvt_sa_swa"),
          ("EMCAD-B2 (our augmentation)", "plug_emcad_b2_sa_swa"), ("Truncated PVT-v2-B2", "plug_emcad_b2_x43_sw_sdf_sa_swa"),
          ("ConvNeXt-Femto", "plug_emcad_b2_cnxf_sw_sdf_sa_swa")]
    need = {}
    for P in "AB":
        for b in BASE:
            need[P, b] = (P, b, PLAIN, SETS[P])
        need[P, "OURS"] = (P, DUAL, ZOOM, SETS[P]); need[P, "DUAL"] = (P, DUAL, DPLAIN, SETS[P])
    for n, m, sub, _ in AB:
        need["ab", n] = ("A", m, sub, UA)
    for n, m, sub, _ in ladB:
        need["abB", n] = ("B", m, sub, UB)
    for n, m, sub, _ in ZT:
        need["z", n] = ("A", m, sub, UA)
    need["z", "default"] = ("A", DUAL, "fov_384_A9_default_poe", UA)
    for n, m in GN:
        need["g0", n] = ("A", m, PLAIN, UA); need["g1", n] = ("A", m, ["fovself_384_0.0_2.0_d65k17"], UA)
    with ProcessPoolExecutor(8) as ex:
        F = dict(zip(need, ex.map(job, need.values())))
    miss = [k for k, v in F.items() if v is None]
    assert not miss, f"missing runs: {miss}"

    # ---- 1 datasets (counts and areas measured from the masks, 2026-12-23)
    D = [r"\multicolumn{5}{l}{\textit{Training}}", ["Kvasir-SEG", "A, training", "720", "720", r"11.1\%"],
         ["Kvasir-SEG", "A, validation", "80", "80", r"12.0\%"], ["Kvasir-SEG and CVC-ClinicDB", "B, training", "1450", "1450", r"9.6\%"],
         r"\multicolumn{5}{l}{\textit{Unseen sets}}"]
    for n, p, a, b, c in (("CVC-ClinicDB", "A", 612, 612, 6.8), ("CVC-ColonDB", "A and B", 380, 380, 3.6), ("ETIS-LaribPolypDB", "A and B", 196, 196, 2.0),
                          ("PolypGen Center 1", "A and B", 256, 251, 6.5), ("PolypGen Center 2", "A and B", 301, 270, 6.1), ("PolypGen Center 3", "A and B", 457, 456, 5.3),
                          ("PolypGen Center 4", "A and B", 227, 146, 3.9), ("PolypGen Center 5", "A and B", 208, 206, 3.2), ("PolypGen Center 6", "A and B", 88, 83, 4.9)):
        D.append([n, p, str(a), str(b), rf"{c}\%"])
    UN = D[5:]
    D += [r"\multicolumn{5}{l}{\textit{Final test, used once}}", ["PolypDB, Vietnam, white light", "A and B", "1000", "1000", r"4.6\%"],
          ["PolypDB, Vietnam, other light modes", "A and B", "200", "200", r"3.4\%"], ["PolypDB, Sweden, white light", "A and B", "30", "30", r"7.9\%"]]
    table("tab_datasets", "Datasets and evaluation protocols.", "tab:datasets", "llccc",
          f"Dataset & Protocol and use & Frames & {st('Frames with', 'a polyp')} & {st('Median', 'polyp area')}" + r" \\", D, rules=(4, 14), sep=3, spare=True,
          note="Median polyp area: share of the frame. Unseen frames without the final test: 2725 in Protocol A (2600 with a polyp) and 2113 in Protocol B (1988 with a polyp).")

    # ---- 2 main results (Protocols A and B, efficiency, significance)
    R, pA, pB = [], [], []
    for b in BASE + ["OURS"]:
        k = BENCH[BKEY.get(b, b)]
        r = [OURS if b == "OURS" else NAME[b] + (r"$^{\mathrm{a}}$" if k.get("eager") else ""), f"{k['params_M']:.2f}", f"{k['gmacs']:.1f}", f"{k['graph_ms_fp32']:.1f}"]
        for P in "AB":
            fr = F[P, b]
            r += [ms(values(fr, SETS[P])), ms(values(fr, SETS[P], "iou"), False), ms(values(fr, SETS[P], small=True), False)]
            if b != "OURS":
                (pA if P == "A" else pB).append((NAME[b], *pval(F[P, "OURS"], fr)))
        R.append(r)
    for c in range(4, 10):
        bold(R, c)
    hd = (r" & & & & \multicolumn{3}{c}{Protocol A, nine unseen sets} & \multicolumn{3}{c}{Protocol B, eight unseen sets} \\" + "\n"
          r"\cmidrule(lr){5-7}\cmidrule(lr){8-10}" + "\n" + f"Model & {st('Parameters', '(millions)')} & {st('Operations', '(billions)')} & {st('Latency', '(milliseconds)')}"
          + f" & Mean Dice & {st('Intersection', 'over union')} & {st('Dice, polyps', r'below 1\%')}" * 2 + r" \\")
    wa, wb = max(p for *_, p in pA), max(p for *_, p in pB)
    table("tab_main_full", "Comparison with other networks on unseen sets.", "tab:mainfull", "lccccccccc", hd, R, wide=True, spare=True, sep=3, rules=R3,
          note=r"Mean Dice: mean $\pm$ standard deviation over three seeds. Our augmentation: strong augmentation and weight averaging. " + ("Full training strategy: also style perturbation and the signed-distance head. " if FULL in BASE else "") + r"Operations: multiply-accumulate operations at $384\times384$. "
          r"Latency: one frame, 32-bit precision, NVIDIA RTX 4070 SUPER. $^{\mathrm{a}}$Timed without graph capture, which this network does not support. "
          rf"TGZ-Net against every other row, paired Wilcoxon signed-rank test per frame: largest $p$ over the three seeds is {tex_p(wa)} in Protocol A and {tex_p(wb)} in Protocol B.")

    # ---- 3 ablation ladder
    R = [[n, f"{pr:.2f}", ms(values(F["ab", n], UA)), ms(values(F["ab", n], UA, "iou"), False), ms(values(F["ab", n], UA, small=True), False)] for n, _, _, pr in AB]
    for c in (2, 3, 4):
        bold(R, c)
    table("tab_ablation_full", "Ablation of TGZ-Net (Protocol A).", "tab:ablationfull", "lcccc",
          f"Variant & {st('Parameters', '(millions)')} & Mean Dice & {st('Intersection', 'over union')} & {st('Dice, polyps', r'below 1\%')}" + r" \\", R, wide=True, spare=True, rules=(4, 6, 9), sep=6,
          note="First block: modules added step by step. Second block: a smaller variant with one shared decoder and low-rank adapters for each branch. "
               "Third block: output of a single branch inside the trained TGZ-Net." + (" Last block: TGZ-Net trained without the named parts of the training strategy." if parts else ""))
    if ladB:
        R = [[n, f"{pr:.2f}", ms(values(F["abB", n], UB)), ms(values(F["abB", n], UB, "iou"), False), ms(values(F["abB", n], UB, small=True), False)] for n, _, _, pr in ladB]
        for c in (2, 3, 4):
            bold(R, c)
        table("tab_ablation_b", "Ablation of TGZ-Net (Protocol B).", "tab:ablationb", "lcccc",
              f"Variant & {st('Parameters', '(millions)')} & Mean Dice & {st('Intersection', 'over union')} & {st('Dice, polyps', r'below 1\%')}" + r" \\", R, spare=True, sep=3)

    # ---- 4 where and how to zoom
    R = [[n, e, ms(values(F["z", n], UA)), ms(values(F["z", n], UA, "iou"), False), ms(values(F["z", n], UA, small=True), False)] for n, _, _, e in ZT]
    for c in (2, 3, 4):
        bold(R, c)
    m, s = ms(values(F["z", "default"], UA))
    table("tab_zoom", "Zoom variants (Protocol A).", "tab:zoomfull", "lcccc",
          f"Variant & {st('Extra compute', '(convolutional branch)')} & Mean Dice & {st('Intersection', 'over union')} & {st('Dice, polyps', r'below 1\%')}" + r" \\", R, wide=True, spare=True, rules=(5, 7, 10), sep=6,
          note=rf"Reference area: share of the frame from which a polyp is no longer enlarged. $^{{\mathrm{{a}}}}$Magnification from the predicted polyp area with reference area 0.05. The inference-only zoom with the same rule gives a mean Dice of {m:.4f}$\,\pm\,${s:.4f}. "
               "For the fine-tuning, the transformer branch is frozen. "
               r"$^{\mathrm{b}}$Built from the networks and the zoom of this study, not the original method. One network guides its own zoom, and its second pass is the result. It is trained further with half of the frames magnified according to the ground truth.")

    # ---- 5 toolbox metrics, averages over the unseen sets
    TB = [("dice_tb", max), ("s_alpha", max), ("e_mean", max), ("wfm", max), ("mae", min)]
    full = {}
    for P in "AB":
        for b in BASE + ["DUAL", "OURS"]:
            fr = F[P, b]
            full[P, b] = [ms(values(fr, SETS[P], c), False) for c, _ in TB[:4]] + [(mae_all(P, b), None)]
    lab = {**NAME, "DUAL": "Dual network (no zoom)", "OURS": OURS}
    R = [[lab[b]] + full["A", b] + full["B", b] for b in BASE + ["DUAL", "OURS"]]
    for c in range(1, 11):
        bold(R, c, min if c in (5, 10) else max)
    hm = f" & {st('Toolbox', 'Dice')} & {st('Structure', 'measure')} & {st('Alignment', 'measure')} & {st('Weighted', 'F-measure')} & {st('Mean absolute', 'error')}"
    table("tab_toolbox", "Secondary metrics on unseen sets.", "tab:toolbox", "lcccccccccc",
          r" & \multicolumn{5}{c}{Protocol A, nine unseen sets} & \multicolumn{5}{c}{Protocol B, eight unseen sets} \\" + "\n" + r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}" + "\nModel" + hm * 2 + r" \\",
          R, wide=True, rules=R3, sep=3, note="Bold: best value of each column. For the mean absolute error, lower is better. Toolbox Dice: Dice averaged over 256 thresholds, as in the public evaluation toolbox for polyp segmentation. "
          "Alignment measure: mean enhanced-alignment measure. The mean absolute error uses all frames, the other metrics use the frames with a polyp.")

    # ---- 6 per centre
    cen = lambda P, b: [ms([f[f.set == u].dice.mean() for f in F[P, b]], False) for u in SETS[P]] + [ms(values(F[P, b], SETS[P]), False)]
    CB = ("polyp_pvt_sa_swa", "plug_emcad_b2_sa_swa", FULL, "DUAL", "OURS"); R = [[lab[b]] + cen("A", b) for b in CB]
    R2 = [[lab[b], "--"] + cen("B", b) for b in CB]
    for c in range(1, 11):
        bold(R, c)
        if c > 1:
            bold(R2, c)
    info = [["Frames (with a polyp)"] + [f"{a} ({b})" for n, p, a, b, c in UN] + ["--"], ["Median polyp area"] + [c for *_, c in UN] + ["--"]]
    rows = info + [r"\multicolumn{11}{l}{\textit{Protocol A}}"] + R + [r"\multicolumn{11}{l}{\textit{Protocol B (CVC-ClinicDB is training data)}}"] + R2
    table("tab_per_centre", "Mean Dice on each unseen set.", "tab:percentre", "lcccccccccc",
          "Model & " + " & ".join(st(*x) for x in [("CVC-", "ClinicDB"), ("CVC-", "ColonDB"), ("ETIS-", "LaribPolypDB")] + [("PolypGen", f"Center {i}") for i in range(1, 7)]) + r" & Average \\",
          rows, wide=True, rules=(2, 8), sep=3, note="Bold: best value of each column. Median polyp area: share of the frame. The average gives each set the same weight.")

    # ---- 7 final test on PolypDB
    G = [["BKAI-WLI"], ["BKAI-BLI", "BKAI-FICE", "BKAI-LCI"], ["Karolinska-WLI"]]; R = []

    def ext(P, m, sub):
        return [[pd.concat([pd.read_csv(f"{ROOT}/runs/{P}/{m}/seed{s}/{sub}/{u}.csv") for u in g]) for g in G] for s in range(3)]
    for n, m, sub in [(NAME[b], b, "eval_ext_s384") for b in BASE] + [("Dual network (no zoom)", DUAL, "eval_ext_s384_poe"), (OURS, DUAL, "eval_ext_s384_extpoe")]:
        r = [n]
        for P in "AB":
            f = ext(P, m, sub)
            r += [ms([x[0].dice.mean() for x in f]), ms([x[0].iou.mean() for x in f], False), ms([x[0][x[0].gt_area < 0.01].dice.mean() for x in f], False), ms([x[1].dice.mean() for x in f], False), ms([x[2].dice.mean() for x in f], False)]
        R.append(r)
    for c in range(1, 11):
        bold(R, c)
    hm = f" & Mean Dice & {st('Intersection', 'over union')} & {st('Dice, polyps', r'below 1\%')} & {st('Other light', 'modes, Dice')} & {st('Sweden,', 'Dice')}"
    table("tab_polypdb", "Final test on PolypDB.", "tab:polypdb", "lcccccccccc",
          r" & \multicolumn{5}{c}{Protocol A} & \multicolumn{5}{c}{Protocol B} \\" + "\n" + r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}" + "\nModel" + hm * 2 + r" \\", R, wide=True, spare=True, rules=R3, sep=3,
          note="First three columns of each protocol: main set, 1000 white light frames from Vietnam, 47 of them with a polyp below 1\\% of the frame. Other light modes: 200 frames from Vietnam. Sweden: 30 white light frames. "
               "All networks were evaluated once without any change. Mean Dice: mean $\\pm$ standard deviation over three seeds.")

    # ---- the two merged tables of the 12-page paper
    E1 = {}
    for b in BASE + ["DUAL", "OURS"]:
        m, sub = {"DUAL": (DUAL, "eval_ext_s384_poe"), "OURS": (DUAL, "eval_ext_s384_extpoe")}.get(b, (b, "eval_ext_s384"))
        for P in "AB":
            f = ext(P, m, sub); E1[P, b] = [ms([x[i].dice.mean() for x in f], False) for i in range(3)]
    R = []
    for b in BASE + ["DUAL", "OURS"]:
        k = BENCH[BKEY.get(b, DUAL if b == "DUAL" else b)]
        r = [lab[b] + (r"$^{\mathrm{a}}$" if k.get("eager") else ""), f"{k['params_M']:.2f}", f"{k['gmacs']:.1f}", f"{k['graph_ms_fp32']:.1f}"]
        for P in "AB":
            fr = F[P, b]
            r += [ms(values(fr, SETS[P])), ms(values(fr, SETS[P], "iou"), False), ms(values(fr, SETS[P], small=True), False), E1[P, b][0]]
        R.append(r)
    for c in range(4, 12):
        bold(R, c)
    v4 = lambda P, i: (max((E1[P, b][i][0], b) for b in BASE + ["DUAL"]), E1[P, "OURS"][i][0])
    lead = {k: v4(*k) for k in (("A", 1), ("B", 1), ("A", 2), ("B", 2))}
    print("best other model on the small PolypDB sets:", lead)
    side = lambda i: " and ".join(f"{lead[P, i][0][0]:.4f} against {lead[P, i][1]:.4f} in Protocol {P}" for P in "AB")
    hm = f" & {st('Mean', 'Dice')} & {st('Intersection', 'over union')} & {st('Dice, polyps', r'below 1\%')} & {st('PolypDB,', 'mean Dice')}"
    table("tab_main", "Comparison with other networks on unseen sets and on PolypDB.", "tab:main", "lccccccccccc",
          r" & & & & \multicolumn{4}{c}{Protocol A, nine unseen sets and PolypDB} & \multicolumn{4}{c}{Protocol B, eight unseen sets and PolypDB} \\" + "\n" + r"\cmidrule(lr){5-8}\cmidrule(lr){9-12}" + "\n"
          + f"Model & {st('Parameters', '(millions)')} & {st('Operations', '(billions)')} & {st('Latency', '(milliseconds)')}" + hm * 2 + r" \\", R, wide=True, sep=2.5, rules=R3,
          note=r"Bold: best value of each column. Mean Dice: mean $\pm$ standard deviation over three seeds. Our augmentation: strong augmentation and weight averaging. Full training strategy: also style perturbation and the signed-distance head. "
          r"Operations and latency: one frame of $384\times384$ pixels, NVIDIA RTX 4070 SUPER. $^{\mathrm{a}}$Timed without graph capture, which this network does not support. "
          rf"Paired Wilcoxon signed-rank test of TGZ-Net against each baseline on the unseen sets: largest $p$ over the three seeds is {tex_p(wa)} in Protocol A and {tex_p(wb)} in Protocol B. "
          rf"PolypDB: final test on 1000 white light frames, used once. On its two small additional sets, the best other model has a higher Dice than TGZ-Net: {side(1)} for 200 frames with other light modes, {side(2)} for 30 frames from Sweden.")
    LA = [("Truncated PVT-v2-B2 branch alone", 0), ("ConvNeXt-Femto branch alone", 1), ("Dual network (both branches)", 2), (r"\textbf{Dual network + guided zoom (TGZ-Net)}", 3),
          ("Dual network, shared decoder", 4), ("Dual network, shared decoder + guided zoom", 5), ("TGZ-Net, output of the transformer branch", 6),
          ("TGZ-Net, output of the convolutional branch, no zoom", 7), ("TGZ-Net, output of the convolutional branch, zoom", 8),
          ("TGZ-Net without style perturbation", 9), ("TGZ-Net without signed-distance head", 10), ("TGZ-Net without both", 11)]
    LZ = ["No zoom (dual network)", r"Whole frame enlarged $1.25\times$$^{\mathrm{a}}$", r"Whole frame enlarged $1.5\times$$^{\mathrm{a}}$", r"\textbf{Transformer-guided zoom (TGZ-Net)}", "Magnification from the predicted polyp area",
          "Convolutional branch guides, transformer zoomed", "Transformer branch guides, both zoomed", r"Zoom also in training, every frame$^{\mathrm{b}}$", r"Zoom also in training, half of the frames$^{\mathrm{b}}$",
          "Convolutional branch fine-tuned with the zoom", r"Scheme of SegMaR, truncated PVT-v2-B2$^{\mathrm{c}}$", r"Scheme of SegMaR, ConvNeXt-Femto$^{\mathrm{c}}$"]
    two = lambda fr: [ms(values(fr, UA)), ms(values(fr, UA, small=True), False)]
    left = [[n] + two(F["ab", AB[i][0]]) for n, i in LA]; right = [[n] + two(F["z", z[0]]) for n, z in zip(LZ, ZT)]
    right = [right[i] for i in (0, 1, 2, 3, 5, 6, 7, 8, 9, 4, 10, 11)]  # same block sizes as the left half
    for h in (left, right):
        bold(h, 1); bold(h, 2)
    rows = [" & ".join(a + b) for a, b in zip(left, right)]
    m, s = ms(values(F["z", "default"], UA)); hh = f"Mean Dice & {st('Dice, polyps', r'below 1\%')}"
    table("tab_ablation", "Ablation study and zoom variants (Protocol A).", r"tab:ablation}\label{tab:zoom", "lcc@{\\hspace{14pt}}lcc".replace("\\\\", "\\"),
          rf"(a) Parts of TGZ-Net & {hh} & (b) Zoom variants & {hh} \\", rows, wide=True, sep=3, rules=(4, 6, 9),
          note=r"Bold: best value of each column. Shared decoder: one decoder with low-rank adapters for each branch, 22.50 million parameters. $^{\mathrm{a}}$Convolutional branch only, with 56\% and 125\% more operations in this branch. "
          rf"$^{{\mathrm{{b}}}}$Magnification from the predicted polyp area with reference area 0.05. At inference only, this area gives {m:.4f}$\,\pm\,${s:.4f}. The row without a mark uses 0.09. "
          r"$^{\mathrm{c}}$Built from the networks and the zoom of this study, not the original method. One network guides its own zoom in a second pass.")

    # ---- spare tables (content already in a figure or merged above)
    bins = [0, 0.01, 0.03, 0.08, 0.2, 1]; R = []
    for n, k in (("Dual network (no zoom)", ("A", "DUAL")), (r"Whole frame enlarged $1.25\times$", ("z", ZT[1][0])), (OURS, ("A", "OURS"))):
        R.append([n] + [ms([f[(f.gt_area > a) & (f.gt_area <= b)].dice.mean() for f in F[k]], False) for a, b in zip(bins, bins[1:])])
    for c in range(1, 6):
        bold(R, c)
    f0 = F["A", "DUAL"][0]
    R.append(["Frames"] + [str(int(((f0.gt_area > a) & (f0.gt_area <= b)).sum())) for a, b in zip(bins, bins[1:])])
    table("tab_size", r"Mean Dice by polyp area (Protocol A, frames of all nine unseen sets pooled, three seeds).", "tab:size", "lccccc",
          r"Model & below 1\% & 1 to 3\% & 3 to 8\% & 8 to 20\% & above 20\% \\", R, spare=True, rules=(3,), sep=3)
    R = []
    for n, _ in GN:
        a, z = values(F["g0", n], UA), values(F["g1", n], UA)
        R.append([n, rf"{np.mean(a):.4f}$\,\pm\,${np.std(a):.4f}", rf"{np.mean(z):.4f}$\,\pm\,${np.std(z):.4f}", f"$+${np.mean(z) - np.mean(a):.4f}"])
    table("tab_generality", "Guided zoom added to other trained networks without retraining (Protocol A, three seeds). Each network guides its own zoom in a second pass.",
          "tab:generality", "lccc", r"Network & Without zoom & With zoom & Gain \\", R, spare=True, sep=3)
    R = []
    for b in [x for x in BASE if not x.endswith("sa_swa")] + ["plug_emcad_b2_x43_sw_sdf_sa_swa", DUAL, LORA, "OURS"]:
        k = BENCH[BKEY.get(b, b)]
        n = {"plug_emcad_b2_x43_sw_sdf_sa_swa": "Truncated PVT-v2-B2", DUAL: "Dual network (no zoom)", LORA: "Shared decoder with low-rank adapters", "OURS": OURS}.get(b, NAME.get(b))
        R.append([n + (r"$^{\mathrm{a}}$" if k.get("eager") else ""), f"{k['params_M']:.2f}", f"{k['gmacs']:.1f}", f"{k['graph_ms_fp32']:.1f}", f"{k['graph_ms_bf16']:.1f}"])
    table("tab_efficiency", r"Efficiency at $384\times384$ (one frame, NVIDIA RTX 4070 SUPER).", "tab:efficiency", "lcccc",
          f"Model & {st('Parameters', '(millions)')} & {st('Operations', '(billions)')} & {st('Latency 32-bit', '(milliseconds)')} & {st('Latency 16-bit', '(milliseconds)')}" + r" \\",
          R, spare=True, sep=3, rules=(10,), note=r"$^{\mathrm{a}}$Timed without graph capture, which this network does not support.")
    ex1 = [("Dual network (no zoom)", F["A", "DUAL"]), (r"Whole frame enlarged $1.25\times$", F["z", ZT[1][0]]), ("Shared decoder with low-rank adapters", F["ab", AB[4][0]])]
    dB = {n: (g, p) for n, g, p in pB}
    R = [[n, f"$+${g:.4f}", tex_p(p), f"$+${dB[n][0]:.4f}", tex_p(dB[n][1])] for n, g, p in pA]
    g, p = pval(F["B", "OURS"], F["B", "DUAL"])
    for i, (n, fr) in enumerate(ex1):
        a, q = pval(F["A", "OURS"], fr); R.append([n, f"$+${a:.4f}", tex_p(q)] + ([f"$+${g:.4f}", tex_p(p)] if i == 0 else ["--", "--"]))
    table("tab_significance", "Paired Wilcoxon signed-rank test per frame, TGZ-Net against each model. The gain is the mean Dice difference over all frames and $p$ is the largest value over the three seeds.",
          "tab:significance", "lcccc", r" & \multicolumn{2}{c}{Protocol A} & \multicolumn{2}{c}{Protocol B} \\" + "\n" + r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" + "\n" + r"Compared with & Gain & Largest $p$ & Gain & Largest $p$ \\",
          R, spare=True, sep=3, rules=(len(BASE),))
    fm = pd.read_csv(f"{ROOT}/runs/analysis/false_marks/summary.csv").set_index(["protocol", "model"])  # scripts/exp/false_marks.py
    R = [[OURS if n.startswith("TGZ") else n] + [f"{fm.loc[(P, n), c]:.{d}f}" for P in "AB" for c, d in (("marked", 1), ("share", 2))] for n in fm.loc["A"].index]
    table("tab_false_marks", "False marks on the 125 unseen frames without a polyp.", "tab:falsemarks", "lcccc",
          r" & \multicolumn{2}{c}{Protocol A} & \multicolumn{2}{c}{Protocol B} \\" + "\n" + r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" + "\nModel" + f" & {st('Frames with', 'a mark (percent)')} & {st('Marked share', 'of frame (percent)')}" * 2 + r" \\",
          R, spare=True, sep=3, rules=(10, 12), note="Mean of three seeds. All 125 frames come from PolypGen. A frame counts if at least one pixel is marked. The share is averaged over all 125 frames.")
    R = []
    for b in BASE + ["DUAL", "OURS"]:
        r = [lab[b]]
        for u in ("CVC-ColonDB", "ETIS-LaribPolypDB"):
            r += [ms([f[f.set == u][c].mean() for f in F["B", b]], False) for c, _ in TB]
        R.append(r)
    for c in range(1, 11):
        bold(R, c, min if c in (5, 10) else max, 3)
    table("tab_toolbox_standard", "Secondary metrics on CVC-ColonDB and ETIS-LaribPolypDB (Protocol B).", "tab:toolboxstandard", "lcccccccccc",
          r" & \multicolumn{5}{c}{CVC-ColonDB} & \multicolumn{5}{c}{ETIS-LaribPolypDB} \\" + "\n" + r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}" + "\nModel" + hm * 2 + r" \\", R, wide=True, spare=True, rules=R3, sep=3)


def mae_all(P, b):
    """mean absolute error uses every frame, also those without a polyp"""
    m, sub = (DUAL, ZOOM) if b == "OURS" else (DUAL, DPLAIN) if b == "DUAL" else (b, PLAIN)
    v = []
    for s in (0, 1, 2):
        run = f"{ROOT}/runs/{P}/{m}/seed{s}"
        d = next(f"{run}/{x}" for x in sub if all(os.path.exists(f"{run}/{x}/{u}.csv") for u in SETS[P]))
        v.append(np.mean([pd.read_csv(f"{d}/{u}.csv").mae.mean() for u in SETS[P]]))
    return float(np.mean(v))


if __name__ == "__main__":
    main()
