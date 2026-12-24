"""Is the gain of TGZ-Net stable when related frames are not counted as independent?
Frames of one set are joined into a group if they look alike (rule of scripts/data_audit.py: difference hash distance <= 6 of
64 and correlation of 32x32 gray thumbnails >= 0.95, groups are connected components). Two results per comparison:
 (1) 95% interval of the gain in the paper's mean Dice (mean over sets, average of three seeds), 10,000 bootstrap samples of
     whole groups inside each set; (2) Wilcoxon signed-rank test with one value per group (largest p over the seeds).
usage: python scripts/exp/cluster_test.py   -> runs/analysis/cluster_test.csv"""
import contextlib, io, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("FUSE", "poe")
with contextlib.redirect_stdout(io.StringIO()):
    from run_data import ROOT, UA, UB, NAME, BASE, DUAL, PLAIN, DPLAIN, ZOOM, per_seed


def feat(rel):
    g = cv2.imread(f"{ROOT}/data/raw/{rel}", cv2.IMREAD_GRAYSCALE)
    d = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(int); t = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(float).ravel()
    return (d[:, 1:] > d[:, :-1]).ravel(), (t - t.mean()) / (t.std() + 1e-9)


def main():
    S = json.load(open(f"{ROOT}/splits/protocol_A.json"))["test"]; grp = {}
    with ProcessPoolExecutor(4) as ex:
        for u in UA:
            n = [i for i, _ in S[u]]; f = list(ex.map(feat, n, chunksize=16)); H = np.array([a for a, _ in f]).astype(int); Z = np.array([b for _, b in f])
            ham = H @ (1 - H.T) + (1 - H) @ H.T; k, lab = connected_components(csr_matrix((ham <= 6) & (Z @ Z.T / 1024 >= 0.95)), directed=False)
            grp.update({i: f"{u}/{l}" for i, l in zip(n, lab)}); print(f"{u}: {len(n)} frames, {k} groups")
    out = []
    for P, sets in (("A", UA), ("B", UB)):
        ours = per_seed(P, DUAL, ZOOM, sets)
        comp = [(NAME[b], b, PLAIN) for b in BASE] + [("Dual network (no zoom)", DUAL, DPLAIN), ("Area rule", DUAL, ["eval_full_s384_fovpoe"])]
        if P == "A":
            comp.append(("Whole image enlarged 1.25 times", DUAL, "asym_384_1.0_1.25_poe"))
        for extra, m in (("EMCAD-B2 (full training strategy)", "plug_emcad_b2_sw_sdf_sa_swa"),):
            comp.append((extra, m, PLAIN))
        if P == "A":
            comp += [("Without style perturbation", "dual_cnxf_sdf_sa_swa", ZOOM), ("Without signed-distance head", "dual_cnxf_sw_sa_swa", ZOOM), ("Without both parts", "dual_cnxf_sa_swa", ZOOM),
                     ("Fine-tuned with the zoom", "dual_cnxf_fovd65e80m20p50_fza_uw_sw_sdf_sa_swa", ["eval_full_s384_poe"]), ("Reversed direction", DUAL, ["eval_full_s384_extbapoe"]), ("Both branches zoomed", DUAL, ["eval_full_s384_extbothpoe"])]
        for n, m, sub in comp:
            fr = per_seed(P, m, sub, sets)
            if fr is None:
                continue
            J = [x.merge(y, on=["set", "name"], suffixes=("_o", "_b")) for x, y in zip(ours, fr)]
            D = pd.concat([j.assign(d=j.dice_o - j.dice_b, seed=s)[["set", "name", "d", "seed"]] for s, j in enumerate(J)]); D["g"] = D.name.map(grp)
            ps = [wilcoxon(x.groupby("g").d.mean()).pvalue for _, x in D.groupby("seed")]
            f = D.groupby(["set", "name", "g"]).d.mean().reset_index(); rng = np.random.default_rng(0); B = np.zeros(10000); gain = 0
            for u in sets:
                q = f[f.set == u].groupby("g").d.agg(["sum", "size"]).to_numpy(); k = len(q); gain += q[:, 0].sum() / q[:, 1].sum() / len(sets)
                w = rng.multinomial(k, np.full(k, 1 / k), size=10000); B += (w @ q[:, 0]) / (w @ q[:, 1]) / len(sets)
            lo, hi = np.percentile(B, [2.5, 97.5])
            out.append(dict(protocol=P, model=n, groups=f.g.nunique(), gain=gain, low=lo, high=hi, largest_p=max(ps)))
    R = pd.DataFrame(out); R.to_csv(f"{ROOT}/runs/analysis/cluster_test.csv", index=False)
    print(R.to_string(index=False, float_format=lambda v: f"{v:.4f}" if abs(v) > 1e-3 else f"{v:.1e}"))


if __name__ == "__main__":
    main()
