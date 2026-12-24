"""Is TGZ-Net the best row on every averaged metric? Compares with all baselines, the dual network and the area rule."""
import contextlib, io, os, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(__file__)); os.environ.setdefault("FUSE", "poe")
with contextlib.redirect_stdout(io.StringIO()):
    from run_data import UA, UB, NAME, BASE, DUAL, PLAIN, DPLAIN, ZOOM, ROOT
import pandas as pd
M = [("dice", 1), ("iou", 1), ("dice_tb", 1), ("s_alpha", 1), ("e_mean", 1), ("wfm", 1), ("mae", 0), ("small", 1)]
def one(a):
    P, n, m, sub = a; S = UA if P == "A" else UB; out = []
    for s in range(3):
        d = next((f"{ROOT}/runs/{P}/{m}/seed{s}/{x}" for x in sub if os.path.exists(f"{ROOT}/runs/{P}/{m}/seed{s}/{x}/{S[-1]}.csv")), None)
        if d is None: return P, n, None
        F = [pd.read_csv(f"{d}/{u}.csv") for u in S]; G = [f[~f.gt_empty] for f in F]; A = pd.concat(G)
        out.append([np.mean([f.mae.mean() for f in F]) if c == "mae" else A[A.gt_area < .01].dice.mean() if c == "small" else np.mean([g[c].mean() for g in G]) for c, _ in M])
    return P, n, np.array(out)
if __name__ == "__main__":
    J = [(P, n, m, s) for P in "AB" for n, m, s in [(NAME[b], b, PLAIN) for b in BASE] + [("EMCAD-B2 (full training strategy)", "plug_emcad_b2_sw_sdf_sa_swa", PLAIN), ("Dual network (no zoom)", DUAL, DPLAIN), ("Area rule", DUAL, ["eval_full_s384_fovpoe"]), ("TGZ-Net", DUAL, ZOOM)]]
    with ProcessPoolExecutor(6) as ex: R = list(ex.map(one, J))
    for P in "AB":
        T = {n: v.mean(0) for p, n, v in R if p == P and v is not None}; o = T["TGZ-Net"]
        print(f"\nProtocol {P}\n{'':36s}" + "".join(f"{c:>9s}" for c, _ in M))
        for n in list(T)[-6:]: print(f"{n:36s}" + "".join(f"{x:9.4f}" for x in T[n]))
        print("rows that beat TGZ-Net:", [(n, c, round(float(v[i]), 4)) for n, v in T.items() for i, (c, up) in enumerate(M) if (v[i] > o[i] if up else v[i] < o[i])] or "none")
