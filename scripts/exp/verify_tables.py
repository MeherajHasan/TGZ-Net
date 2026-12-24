"""Independent check of every number in the LaTeX tables against the original per-image results, the benchmark log and the masks.
It shares no code with make_tables.py or make_latex_tables.py.
usage: python scripts/exp/verify_tables.py [table folder, default paper/ready/tables]"""
import ast, csv, json, re, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "paper/ready/tables"
B8 = ["CVC-ColonDB", "ETIS-LaribPolypDB"] + [f"PolypGen-C{i}" for i in range(1, 7)]
SETS = {"A": ["CVC-ClinicDB"] + B8, "B": B8}
E, D = "eval_full_s384", "dual_cnxf_sw_sdf_sa_swa"
LORA = "dual_cnxf_sdlora_sw_sdf_sa_swa"
BASE = [("UNet", "unet"), ("UNet++", "unetpp"), ("PraNet", "pranet"), ("CFANet", "cfanet"), ("MEGANet", "meganet"), ("SegFormer-B0", "segformer_b0"),
        ("EMCAD-B0", "emcad_b0"), ("PVT-CASCADE", "pvt_cascade"), ("EMCAD-B2", "emcad_b2"), ("Polyp-PVT", "polyp_pvt"),
        ("EMCAD-B2 (our augmentation)", "plug_emcad_b2_sa_swa"), ("Polyp-PVT (our augmentation)", "polyp_pvt_sa_swa")]
OURS, DUAL = ("TGZ-Net (ours)", D, E + "_extpoe"), ("Dual network (no zoom)", D, E + "_poe")
MAIN = [(n, m, E) for n, m in BASE]
done = lambda P, m, sub: all((ROOT / "runs" / P / m / f"seed{s}" / sub / f"{SETS[P][-1]}.csv").exists() for s in range(3))
if done("A", "plug_emcad_b2_sw_sdf_sa_swa", E) and done("B", "plug_emcad_b2_sw_sdf_sa_swa", E): MAIN.append(("EMCAD-B2 (full training strategy)", "plug_emcad_b2_sw_sdf_sa_swa", E))
NM = len(MAIN)
TB = ["dice_tb", "s_alpha", "e_mean", "wfm", "mae"]
_c = {}


def rows(P, m, sub, s, u):
    k = (P, m, sub, s, u)
    if k not in _c:
        with open(ROOT / "runs" / P / m / f"seed{s}" / sub / f"{u}.csv") as f: _c[k] = list(csv.DictReader(f))
    return _c[k]


def val(P, m, sub, s, u, col, every=False):
    return [float(r[col]) for r in rows(P, m, sub, s, u) if every or r["gt_empty"] == "False"]


def avg(P, m, sub, col):  # one number per seed: mean over the unseen sets
    return [np.mean([np.mean(val(P, m, sub, s, u, col, col == "mae")) for u in SETS[P]]) for s in range(3)]


def size(P, m, sub, lo, hi, closed=True):  # pooled frames, one number per seed
    out = []
    for s in range(3):
        v = [float(r["dice"]) for u in SETS[P] for r in rows(P, m, sub, s, u) if r["gt_empty"] == "False"
             and (lo < float(r["gt_area"]) <= hi if closed else float(r["gt_area"]) < hi)]
        out.append(np.mean(v))
    return out


def test(P, a, b):
    g, p = [], []
    for s in range(3):
        x, y = [], []
        for u in SETS[P]:
            A = {r["name"]: float(r["dice"]) for r in rows(P, *a, s, u) if r["gt_empty"] == "False"}
            B = {r["name"]: float(r["dice"]) for r in rows(P, *b, s, u) if r["gt_empty"] == "False"}
            assert A.keys() == B.keys()
            x += [A[k] for k in A]; y += [B[k] for k in A]
        g.append(np.mean(np.array(x) - np.array(y))); p.append(wilcoxon(x, y).pvalue)
    return float(np.mean(g)), max(p)


f4 = lambda v: f"{np.mean(v):.4f}"
pm = lambda v: f"{np.mean(v):.4f}±{np.std(v):.4f}"


def tp(p):
    if p < 1e-300: return "<10^-300"
    e = int(np.floor(np.log10(p))); return f"{p / 10 ** e:.1f}x10^{e}"


def clean(c):
    c = re.sub(r"\{\\tiny\$\\,\\pm\\,\$([\d.]+)\}", r"±\1", c).replace(r"$\,\pm\,$", "±")
    c = re.sub(r"\$<10\^\{(-\d+)\}\$", r"<10^\1", c); c = re.sub(r"\$([\d.]+)\\times10\^\{(-?\d+)\}\$", r"\1x10^\2", c)
    c = re.sub(r"\$\^\{(?:\\dagger|\\mathrm\{[abc]\}|\*)\}\$", "", c); c = re.sub(r"\\textbf\{([^{}]*(?:\$[^$]*\$)?[^{}]*)\}", r"\1", c)
    return c.replace(r"\%", "%").replace("$+$", "+").replace("$+", "+").replace("$", "").replace(r"\times", "x").strip()


def parse(name):
    t = next(DIR.rglob(name + ".tex")).read_text(); b = t[t.index(r"\midrule"):t.index(r"\bottomrule")]
    out = [(clean(l.rstrip("\\ ").split("&")[0]), [clean(c) for c in l.rstrip("\\ ").split("&")[1:]], [r"\textbf" in c for c in l.split("&")[1:]])
           for l in b.split("\n") if "&" in l]
    return out, clean(t[t.index(r"\bottomrule"):])


def mask(p):
    m = cv2.imread(str(ROOT / "data/raw" / p), 0); return float((m > 127).mean())


def main():
    bad = total = 0

    def check(name, want, note=()):
        nonlocal bad, total
        got, foot = parse(name); n = 0
        if len(got) != len(want): print(f"  {name}: {len(got)} rows, expected {len(want)}"); bad += 1
        for (gl, gc, _), (wl, wc) in zip(got, want):
            if gl.replace(" ", "") != wl.replace(" ", ""): print(f"  {name}: row '{gl}' expected '{wl}'"); bad += 1
            if len(gc) != len(wc): print(f"  {name}: {gl}: {len(gc)} cells, expected {len(wc)}"); bad += 1
            for i, (g, w) in enumerate(zip(gc, wc)):
                total += 1; n += 1
                if g != w: print(f"  WRONG {name} | {gl} | column {i + 2}: table {g}, original {w}"); bad += 1
        for w in note:
            total += 1; n += 1
            if w not in foot: print(f"  WRONG {name} note: {w} not found"); bad += 1
        print(f"{name}: {n} values checked"); return got

    def bolds(name, got, groups, low=()):
        nonlocal bad
        for a, b in groups:
            for c in range(len(got[a][1])):
                try: v = [float(r[1][c].split("±")[0].rstrip("%")) for r in got[a:b]]
                except ValueError: continue
                if not any(r[2][c] for r in got[a:b]): continue
                best = (min if c in low else max)(v)
                for r, x in zip(got[a:b], v):
                    if r[2][c] != (x == best): print(f"  WRONG BOLD {name} | {r[0]} | column {c + 2}"); bad += 1

    BN = {}
    for f in ("q115_bench.out", "q94.out", "bench_final.out"):  # later files win
        q = ROOT / "runs/queues" / f
        for l in open(q) if q.exists() else ():
            if l.startswith("BENCH"): d = ast.literal_eval(l[6:]); BN[d["model"]] = d
    alias = {"polyp_pvt_sa_swa": "polyp_pvt", "plug_emcad_b2_sa_swa": "emcad_b2", "plug_emcad_b2_sw_sdf_sa_swa": "emcad_b2"}
    bn = lambda m, zoom=False: BN["dual_cnxf_fovd65e80m20p0_sw_sdf_sa_swa" if zoom else alias.get(m, m)]
    pr = lambda m: f"{bn(m)['params_M']:.2f}"

    # datasets from the split files and the masks
    sp = {P: json.load(open(ROOT / f"splits/protocol_{P}.json")) for P in "AB"}
    print("split keys:", {P: {k: (len(v) if isinstance(v, list) else list(v) if isinstance(v, dict) else v) for k, v in sp[P].items()} for P in sp})
    T = {P: sp[P].get("test") or sp[P].get("tests") for P in sp}
    L = [("Kvasir-SEG", "A, training", sp["A"]["train"]), ("Kvasir-SEG", "A, validation", sp["A"]["val"]), ("Kvasir-SEG and CVC-ClinicDB", "B, training", sp["B"]["train"]),
         ("CVC-ClinicDB", "A", T["A"]["CVC-ClinicDB"])] + [(u.replace("-C", " Center ") if u[-2] == "C" else u, "A and B", T["A"][u]) for u in B8]
    X = json.load(open(ROOT / "splits/external_polypdb.json"))["test"]; XG = [["BKAI-WLI"], ["BKAI-BLI", "BKAI-FICE", "BKAI-LCI"], ["Karolinska-WLI"]]
    L += [(n, "A and B", sum((X[u] for u in g), [])) for n, g in zip(("PolypDB, Vietnam, white light", "PolypDB, Vietnam, other light modes", "PolypDB, Sweden, white light"), XG)]
    with ProcessPoolExecutor(8) as ex: ar = [list(ex.map(mask, [x[1] for x in l], chunksize=32)) for *_, l in L]
    W = []
    for (n, use, l), a in zip(L, ar):
        a = np.array(a); W.append((n, [use, str(len(a)), str(int((a > 0).sum())), f"{np.median(a[a > 0]) * 100:.1f}%"]))
    WD = W
    un = {P: (sum(len(T[P][u]) for u in SETS[P]), sum(sum(r["gt_empty"] == "False" for r in rows(P, "unet", E, 0, u)) for u in SETS[P])) for P in "AB"}
    check("tab_datasets", W, [f"{un['A'][0]} in Protocol A ({un['A'][1]} with", f"{un['B'][0]} in Protocol B ({un['B'][1]} with"])

    TA = {P: {n: test(P, OURS[1:], (m, s)) for n, m, s in MAIN} for P in "AB"}
    W = []
    for n, m, s in MAIN + [OURS]:
        k = bn(m, n == OURS[0]); c = [f"{k['params_M']:.2f}", f"{k['gmacs']:.1f}", f"{k['graph_ms_fp32']:.1f}"]
        for P in "AB": c += [pm(avg(P, m, s, "dice")), f4(avg(P, m, s, "iou")), f4(size(P, m, s, 0, .01, False))]
        W.append((n, c))
    PV = [f"{tp(max(p for _, p in TA[P].values()))} in Protocol {P}" for P in "AB"]
    g = check("tab_main_full", W, PV); bolds("tab_main_full", g, [(0, NM + 1)])

    tri = lambda m, s: [pm(avg("A", m, s, "dice")), f4(avg("A", m, s, "iou")), f4(size("A", m, s, 0, .01, False))]
    AB = [("Truncated PVT-v2-B2 branch alone", "plug_emcad_b2_x43_sw_sdf_sa_swa", E), ("ConvNeXt-Femto branch alone", "plug_emcad_b2_cnxf_sw_sdf_sa_swa", E),
          ("Dual network (both branches)", D, E + "_poe"), ("Dual network + guided zoom (TGZ-Net)", D, E + "_extpoe"),
          ("Dual network, shared decoder with low-rank adapters", LORA, E + "_poe"), ("Shared decoder with low-rank adapters + guided zoom", LORA, E + "_extpoe"),
          ("TGZ-Net, transformer branch output", D, E + "_bra_only"), ("TGZ-Net, convolutional branch output without zoom", D, E + "_brb_only"),
          ("TGZ-Net, convolutional branch output with zoom", D, E + "_extbz_only")]
    PT = [("TGZ-Net without style perturbation", "dual_cnxf_sdf_sa_swa"), ("TGZ-Net without signed-distance head", "dual_cnxf_sw_sa_swa"), ("TGZ-Net without style perturbation and signed-distance head", "dual_cnxf_sa_swa")]
    PT = [(n, m) for n, m in PT if done("A", m, E + "_extpoe")]
    if PT: AB += [(n, m, E + "_extpoe") for n, m in PT]; BN.update({m: BN[D] for _, m in PT})
    g = check("tab_ablation_full", [(n, [pr(m)] + tri(m, s)) for n, m, s in AB]); bolds("tab_ablation_full", g, [(0, len(AB))])
    if done("B", AB[1][1], E):
        g = check("tab_ablation_b", [(n, [pr(m)] + [pm(avg("B", m, s, "dice")), f4(avg("B", m, s, "iou")), f4(size("B", m, s, 0, .01, False))]) for n, m, s in AB[:4]]); bolds("tab_ablation_b", g, [(0, 4)])

    Z = [("No zoom (dual network)", D, "fov_384_A9_off_poe", "0"), ("Whole frame enlarged 1.25x, convolutional branch", D, "asym_384_1.0_1.25_poe", f"+{1.25 ** 2 * 100 - 100:.0f}%"),
         ("Whole frame enlarged 1.5x, convolutional branch", D, "asym_384_1.0_1.5_poe", f"+{1.5 ** 2 * 100 - 100:.0f}%"), ("Transformer-guided zoom, inference only (TGZ-Net)", D, E + "_extpoe", "0"),
         ("Convolutional branch guides, transformer branch zoomed", D, E + "_extbapoe", "0"),
         ("Transformer branch guides, both branches zoomed", D, E + "_extbothpoe", "second transformer pass"),
         ("Zoom also in training, every frame", "dual_cnxf_fovd65a05_sw_sdf_sa_swa", E + "_poe", "0"), ("Zoom also in training, half of the frames", "dual_cnxf_fovd65a05p50_sw_sdf_sa_swa", E + "_poe", "0"),
         ("Convolutional branch fine-tuned with the zoom", "dual_cnxf_fovd65e80m20p50_fza_uw_sw_sdf_sa_swa", E + "_poe", "0"),
         ("Scheme of SegMaR, truncated PVT-v2-B2", "selfzoom_plug_emcad_b2_x43_sw_sdf_sa_swa", E, "one network, two passes"),
         ("Scheme of SegMaR, ConvNeXt-Femto", "selfzoom_plug_emcad_b2_cnxf_sw_sdf_sa_swa", E, "one network, two passes")]
    Z.insert(4, ("Magnification from the predicted polyp area, reference area 0.09", D, E + "_fovpoe", "0"))
    g = check("tab_zoom", [(n, [e] + tri(m, s)) for n, m, s, e in Z], [pm(avg("A", D, "fov_384_A9_default_poe", "dice"))]); bolds("tab_zoom", g, [(0, 12)])

    W = [(n, [f4(avg(P, m, s, c)) for P in "AB" for c in TB]) for n, m, s in MAIN + [DUAL, OURS]]
    g = check("tab_toolbox", W); bolds("tab_toolbox", g, [(0, NM + 2)], (4, 9))
    per = lambda P, m, s: [f4([np.mean(val(P, m, s, k, u, "dice")) for k in range(3)]) for u in SETS[P]] + [f4(avg(P, m, s, "dice"))]
    Q = [MAIN[11], MAIN[10], MAIN[12], DUAL, OURS]
    I = {n: c for n, c in WD}
    IR = [("Frames (with a polyp)", [f"{I[k][1]} ({I[k][2]})" for k in [x[0] for x in L[3:12]]] + ["--"]), ("Median polyp area", [I[k][3] for k in [x[0] for x in L[3:12]]] + ["--"])]
    g = check("tab_per_centre", IR + [(n, per("A", m, s)) for n, m, s in Q] + [(n, ["--"] + per("B", m, s)) for n, m, s in Q]); bolds("tab_per_centre", g, [(2, 7), (7, 12)])

    xv = lambda P, m, sub, g, c, small=False: [np.mean([float(r[c]) for u in g for r in rows(P, m, sub, s, u) if not small or float(r["gt_area"]) < .01]) for s in range(3)]
    W = []
    for n, m, s in MAIN + [DUAL, OURS]:
        s = s.replace("eval_full", "eval_ext"); W.append((n, [y for P in "AB" for y in (pm(xv(P, m, s, XG[0], "dice")), f4(xv(P, m, s, XG[0], "iou")), f4(xv(P, m, s, XG[0], "dice", True)), f4(xv(P, m, s, XG[1], "dice")), f4(xv(P, m, s, XG[2], "dice")))]))
    k47 = sum(float(r["gt_area"]) < .01 for r in rows("A", D, "eval_ext_s384_poe", 0, "BKAI-WLI"))
    g = check("tab_polypdb", W, [f"{k47} of them"]); bolds("tab_polypdb", g, [(0, NM + 2)])

    # the merged tables of the 12-page paper
    W = []
    for n, m, s in MAIN + [DUAL, OURS]:
        k = bn(m, n == OURS[0]); c = [f"{k['params_M']:.2f}", f"{k['gmacs']:.1f}", f"{k['graph_ms_fp32']:.1f}"]
        for P in "AB": c += [pm(avg(P, m, s, "dice")), f4(avg(P, m, s, "iou")), f4(size(P, m, s, 0, .01, False)), f4(xv(P, m, s.replace("eval_full", "eval_ext"), XG[0], "dice"))]
        W.append((n, c))
    sm = lambda P, i: (f4(max((xv(P, m, s.replace("eval_full", "eval_ext"), XG[i], "dice") for _, m, s in MAIN + [DUAL]), key=np.mean)), f4(xv(P, D, "eval_ext_s384_extpoe", XG[i], "dice")))
    nt = [" and ".join("%s against %s in Protocol %s" % (*sm(P, i), P) for P in "AB") + tail for i, tail in ((1, " for 200 frames with other light modes"), (2, " for 30 frames from Sweden"))]
    g = check("tab_main", W, PV + nt); bolds("tab_main", g, [(0, NM + 2)])
    LA = ["Truncated PVT-v2-B2 branch alone", "ConvNeXt-Femto branch alone", "Dual network (both branches)", "Dual network + guided zoom (TGZ-Net)", "Dual network, shared decoder", "Dual network, shared decoder + guided zoom",
          "TGZ-Net, output of the transformer branch", "TGZ-Net, output of the convolutional branch, no zoom", "TGZ-Net, output of the convolutional branch, zoom", "TGZ-Net without style perturbation", "TGZ-Net without signed-distance head", "TGZ-Net without both"]
    LZ = ["No zoom (dual network)", "Whole frame enlarged 1.25x", "Whole frame enlarged 1.5x", "Transformer-guided zoom (TGZ-Net)", "Magnification from the predicted polyp area", "Convolutional branch guides, transformer zoomed", "Transformer branch guides, both zoomed",
          "Zoom also in training, every frame", "Zoom also in training, half of the frames", "Convolutional branch fine-tuned with the zoom", "Scheme of SegMaR, truncated PVT-v2-B2", "Scheme of SegMaR, ConvNeXt-Femto"]
    pz = lambda m, s: [tri(m, s)[0], tri(m, s)[2]]
    g = check("tab_ablation", [(a, pz(*x[1:3]) + [z] + pz(*y[1:3])) for a, x, i in zip(LA, AB, (0, 1, 2, 3, 5, 6, 7, 8, 9, 4, 10, 11)) for z, y in [(LZ[i], Z[i])]], [pm(avg("A", D, "fov_384_A9_default_poe", "dice")), pr(LORA) + " million", "56% and 125%"])
    bolds("tab_ablation", g, [(0, 12)])

    bn5 = [0, .01, .03, .08, .2, 1]; S3 = [DUAL, ("Whole frame enlarged 1.25x", D, "asym_384_1.0_1.25_poe"), OURS]
    cnt = [str(sum(a < float(r["gt_area"]) <= b for u in SETS["A"] for r in rows("A", D, E + "_poe", 0, u) if r["gt_empty"] == "False")) for a, b in zip(bn5, bn5[1:])]
    g = check("tab_size", [(n, [f4(size("A", m, s, a, b)) for a, b in zip(bn5, bn5[1:])]) for n, m, s in S3] + [("Frames", cnt)]); bolds("tab_size", g, [(0, 3)])
    W = []
    for n, m in BASE[9:10] + BASE[8:9] + BASE[11:12] + BASE[10:11] + [("Truncated PVT-v2-B2", AB[0][1]), ("ConvNeXt-Femto", AB[1][1])]:
        a, z = avg("A", m, E, "dice"), avg("A", m, "fovself_384_0.0_2.0_d65k17", "dice"); W.append((n, [pm(a), pm(z), f"+{np.mean(z) - np.mean(a):.4f}"]))
    check("tab_generality", W)
    W = []
    for n, m in BASE[:10] + [("Truncated PVT-v2-B2", AB[0][1]), (DUAL[0], D), ("Shared decoder with low-rank adapters", LORA), (OURS[0], "z")]:
        k = bn(m, m == "z"); W.append((n, [f"{k['params_M']:.2f}", f"{k['gmacs']:.1f}", f"{k['graph_ms_fp32']:.1f}", f"{k['graph_ms_bf16']:.1f}"]))
    check("tab_efficiency", W)
    two = lambda r: [f"+{r[0]:.4f}", tp(r[1])]
    W = [(n, two(TA["A"][n]) + two(TA["B"][n])) for n, *_ in MAIN] + [(DUAL[0], two(test("A", OURS[1:], DUAL[1:])) + two(test("B", OURS[1:], DUAL[1:]))),
         (S3[1][0], two(test("A", OURS[1:], S3[1][1:])) + ["--", "--"]), ("Shared decoder with low-rank adapters", two(test("A", OURS[1:], (LORA, E + "_poe"))) + ["--", "--"])]
    check("tab_significance", W)
    W = [(n, [f"{np.mean([np.mean(val('B', m, s, k, u, c)) for k in range(3)]):.3f}" for u in B8[:2] for c in TB]) for n, m, s in MAIN + [DUAL, OURS]]
    g = parse("tab_toolbox_standard")[0]
    if len(g[0][1][0]) > 5: W = [(n, [f"{np.mean([np.mean(val('B', m, s, k, u, c)) for k in range(3)]):.4f}" for u in B8[:2] for c in TB]) for n, m, s in MAIN + [DUAL, OURS]]
    g = check("tab_toolbox_standard", W); bolds("tab_toolbox_standard", g, [(0, NM + 2)], (4, 9))
    fr = defaultdict(list)
    for q in csv.DictReader(open(ROOT / "runs/analysis/false_marks/frames.csv")): fr[q["protocol"], q["model"]].append(float(q["share"]))
    pc = lambda P, m, s: 100 * np.mean([q["pred_empty"] == "False" for k in range(3) for u in SETS[P] for q in rows(P, m, s, k, u) if q["gt_empty"] == "True"])
    check("tab_false_marks", [(n, [x for P in "AB" for x in (f"{pc(P, m, s):.1f}", f"{100 * np.mean(fr[P, n]):.2f}")]) for n, m, s in MAIN + [DUAL, OURS]])
    print(f"\n{total} values checked, {bad} problems")


if __name__ == "__main__":
    main()
