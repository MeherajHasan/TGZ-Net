"""Results of the final external test on PolypDB. Written before the results were read.
Primary set: BKAI-WLI. Secondary: BKAI-BLI, BKAI-FICE, BKAI-LCI (reported per light mode and pooled) and Karolinska-WLI.
usage: python scripts/exp/ext_results.py  -> runs/analysis/ext_results.csv, ext_tests.csv"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import wilcoxon
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); D = "dual_cnxf_sw_sdf_sa_swa"; E = "eval_ext_s384"
MODELS = [("UNet", "unet", E), ("UNet++", "unetpp", E), ("PraNet", "pranet", E), ("CFANet", "cfanet", E), ("MEGANet", "meganet", E), ("SegFormer-B0", "segformer_b0", E), ("EMCAD-B0", "emcad_b0", E),
          ("PVT-CASCADE", "pvt_cascade", E), ("EMCAD-B2", "emcad_b2", E), ("Polyp-PVT", "polyp_pvt", E), ("EMCAD-B2 (our augmentation)", "plug_emcad_b2_sa_swa", E), ("Polyp-PVT (our augmentation)", "polyp_pvt_sa_swa", E),
          ("EMCAD-B2 (full training strategy)", "plug_emcad_b2_sw_sdf_sa_swa", E), ("Dual network (no zoom)", D, E + "_poe"), ("TGZ-Net", D, E + "_extpoe")]
GROUPS = {"Vietnam, white light": ["BKAI-WLI"], "Vietnam, other light": ["BKAI-BLI", "BKAI-FICE", "BKAI-LCI"], "Sweden, white light": ["Karolinska-WLI"]}
COL = ["dice", "iou", "dice_tb", "s_alpha", "e_mean", "wfm", "mae"]


def load(P, m, sub):
    out = []
    for s in range(3):
        f = [f"{ROOT}/runs/{P}/{m}/seed{s}/{sub}/{u}.csv" for v in GROUPS.values() for u in v]
        if not all(map(os.path.exists, f)):
            return None
        out.append(pd.concat([pd.read_csv(p).assign(set=os.path.basename(p)[:-4]) for p in f]))
    return out


def feat(rel):
    g = cv2.imread(f"{ROOT}/data/raw/{rel}", cv2.IMREAD_GRAYSCALE); d = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(int); t = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(float).ravel()
    return (d[:, 1:] > d[:, :-1]).ravel(), (t - t.mean()) / (t.std() + 1e-9)


def main():
    R, W = [], []
    F = {(P, n): load(P, m, s) for P in "AB" for n, m, s in MODELS}; print("missing:", [k for k, v in F.items() if v is None])
    names = sorted(set(F["A", "TGZ-Net"][0].query("set=='BKAI-WLI'").name))
    with ProcessPoolExecutor(8) as ex:
        z = list(ex.map(feat, names, chunksize=16))
    H = np.array([a for a, _ in z]).astype(int); T = np.array([b for _, b in z])
    k, lab = connected_components(csr_matrix(((H @ (1 - H.T) + (1 - H) @ H.T) <= 6) & (T @ T.T / 1024 >= .95)), directed=False); grp = dict(zip(names, lab)); print(len(names), "primary frames in", k, "groups")
    for (P, n), fr in F.items():
        if fr is None:
            continue
        for g, sets in GROUPS.items():
            v = [f[f.set.isin(sets)] for f in fr]; r = dict(protocol=P, model=n, group=g, n=len(v[0]))
            for c in COL:
                a = [x[c].mean() for x in v]; r[c] = np.mean(a); r[c + "_sd"] = np.std(a)
            r["small"] = np.mean([x[x.gt_area < .01].dice.mean() for x in v]); r["n_small"] = int((v[0].gt_area < .01).sum()); R.append(r)
        if n == "TGZ-Net":
            continue
        J = [a[a.set == "BKAI-WLI"].merge(b[b.set == "BKAI-WLI"], on="name", suffixes=("_o", "_b")) for a, b in zip(F[P, "TGZ-Net"], fr)]
        A = pd.concat([j.assign(d=j.dice_o - j.dice_b)[["name", "d"]] for j in J]).groupby("name").d.mean().reset_index(); A["g"] = A.name.map(grp); q = A.groupby("g").d.agg(["sum", "size"]).to_numpy()
        w = np.random.default_rng(0).multinomial(len(q), np.full(len(q), 1 / len(q)), size=10000); b = (w @ q[:, 0]) / (w @ q[:, 1]); lo, hi = np.percentile(b, [2.5, 97.5])
        W.append(dict(protocol=P, model=n, gain=A.d.mean(), low=lo, high=hi, seeds=" ".join(f"{(j.dice_o - j.dice_b).mean():+.4f}" for j in J), largest_p=max(wilcoxon(j.dice_o, j.dice_b).pvalue for j in J)))
    R, W = pd.DataFrame(R), pd.DataFrame(W); R.to_csv(f"{ROOT}/runs/analysis/ext_results.csv", index=False); W.to_csv(f"{ROOT}/runs/analysis/ext_tests.csv", index=False)
    pd.set_option("display.width", 250)
    for g in GROUPS:
        for P in "AB":
            r = R[(R.group == g) & (R.protocol == P)]; print(f"\n{g}, Protocol {P}, {r.n.iloc[0]} frames, {r.n_small.iloc[0]} below 1%"); print(r[["model", "dice", "dice_sd", "small"] + COL[1:]].round(4).to_string(index=False))
    print("\nTGZ-Net minus row, primary set"); print(W.to_string(index=False, float_format=lambda v: f"{v:.4f}" if abs(v) > 1e-3 or v == 0 else f"{v:.1e}"))


if __name__ == "__main__":
    main()
