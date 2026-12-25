"""Lead and zoom gain of TGZ-Net without the 60 frames of CVC-300, on which two zoom settings were first selected.
All 60 frames are part of CVC-ColonDB. The 95% intervals come from a bootstrap over groups of similar frames, as in cluster_test.py.
Gains are computed before rounding: 0.01177 on all frames of Protocol A, which the table gives as 0.8388 - 0.8271 = 0.0117.
usage: python scripts/exp/without_cvc300.py"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

os.environ["FUSE"] = "poe"
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from cluster_test import feat
from run_data import BASE, DPLAIN, DUAL, PLAIN, UA, UB, ZOOM, per_seed

FULL = "plug_emcad_b2_sw_sdf_sa_swa"  # strongest baseline: EMCAD-B2 with the full training strategy


def groups(test):
    """Group of look-alike frames for every image of the unseen sets."""
    out = {}
    with ProcessPoolExecutor(6) as ex:
        for u in UA:
            names = [i for i, _ in test[u]]
            f = list(ex.map(feat, names, chunksize=16))
            H, Z = np.array([a for a, _ in f]).astype(int), np.array([b for _, b in f])
            ham = H @ (1 - H.T) + (1 - H) @ H.T
            _, lab = connected_components(csr_matrix((ham <= 6) & (Z @ Z.T / 1024 >= .95)), directed=False)
            out.update({i: f"{u}/{l}" for i, l in zip(names, lab)})
    return out


def mean_dice(F, sets):
    return np.mean([[x[x.set == u].dice.mean() for u in sets] for x in F])


def gain(ours, other, sets, grp):
    """Gain in mean Dice, averaged over the seeds, with its 95% interval."""
    D = pd.concat([a.merge(b, on=["set", "name"]).assign(d=lambda j: j.dice_x - j.dice_y) for a, b in zip(ours, other)])
    D = D.groupby(["set", "name"]).d.mean().reset_index()
    D["g"] = D.name.map(grp)
    rng, boot, g = np.random.default_rng(0), 0, 0
    for u in sets:
        q = D[D.set == u].groupby("g").d.agg(["sum", "size"]).to_numpy()
        w = rng.multinomial(len(q), np.full(len(q), 1 / len(q)), size=10000)
        boot = boot + (w @ q[:, 0]) / (w @ q[:, 1]) / len(sets)
        g += q[:, 0].sum() / q[:, 1].sum() / len(sets)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return f"{g:.4f} [{lo:.4f}, {hi:.4f}]"


if __name__ == "__main__":
    test = json.load(open("splits/protocol_A.json"))["test"]
    grp = groups(test)
    c300 = {os.path.basename(i) for i, _ in test["CVC-300"]}
    drop = {i for i, _ in test["CVC-ColonDB"] if os.path.basename(i) in c300}
    print(len(c300), "frames in CVC-300,", len(drop), "of them in CVC-ColonDB")
    for P, sets in (("A", UA), ("B", UB)):
        ours, dual = per_seed(P, DUAL, ZOOM, sets), per_seed(P, DUAL, DPLAIN, sets)
        base = {b: per_seed(P, b, PLAIN, sets) for b in dict.fromkeys([*BASE, FULL])}
        for tag, out in (("all frames", set()), ("without the frames of CVC-300", drop)):
            cut = lambda F: [x[~x.name.isin(out)] for x in F]
            best = max(mean_dice(cut(v), sets) for v in base.values())
            print(f"Protocol {P}, {tag}: TGZ-Net {mean_dice(cut(ours), sets):.4f}, best baseline {best:.4f}, "
                  f"lead over EMCAD-B2 with the full training strategy {gain(cut(ours), cut(base[FULL]), sets, grp)}, "
                  f"gain of the zoom {gain(cut(ours), cut(dual), sets, grp)}", flush=True)
