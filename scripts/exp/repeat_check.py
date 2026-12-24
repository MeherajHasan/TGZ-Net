"""Exact repeats inside the unseen test sets, and their effect on the results of the paper.
Two frames are repeats if their decoded RGB pixels are identical (SHA-256 of shape and pixels). The first frame by file name
is kept. Reports, per protocol: mean Dice of every compared network with and without the repeats, the rank of TGZ-Net on every
averaged metric, and the largest p value of the paired Wilcoxon test.
usage: python scripts/exp/repeat_check.py   -> runs/analysis/repeats/{pairs,dice,wilcoxon}.csv and a printed summary"""
import contextlib, hashlib, io, json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np, pandas as pd
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("FUSE", "poe")
with contextlib.redirect_stdout(io.StringIO()):
    from run_data import ROOT, UA, UB, NAME, BASE, DUAL, PLAIN, DPLAIN, ZOOM

OUT = f"{ROOT}/runs/analysis/repeats"
METRICS = {"dice": max, "iou": max, "dice_tb": max, "s_alpha": max, "e_mean": max, "wfm": max, "mae": min}


def digest(rel):
    a = cv2.imread(f"{ROOT}/data/raw/{rel}", cv2.IMREAD_COLOR)
    return hashlib.sha256(str(a.shape).encode() + a.tobytes()).hexdigest()


def load(a):
    """per-seed frames of one network, frames without a polyp included (the mean absolute error needs them)"""
    P, m, subs, sets = a
    out = []
    for s in (0, 1, 2):
        run = f"{ROOT}/runs/{P}/{m}/seed{s}"
        d = next(f"{run}/{x}" for x in subs if all(os.path.exists(f"{run}/{x}/{u}.csv") for u in sets))
        out.append(pd.concat([pd.read_csv(f"{d}/{u}.csv").assign(set=u) for u in sets], ignore_index=True))
    return out


def mean(fr, sets, c):
    f = [x if c == "mae" else x[~x.gt_empty] for x in fr]
    return float(np.mean([[x[x.set == u][c].mean() for u in sets] for x in f]))


def main():
    os.makedirs(OUT, exist_ok=True)
    S = {P: json.load(open(f"{ROOT}/splits/protocol_{P}.json")) for P in "AB"}
    frames = [(u, i, m) for u in UA for i, m in S["A"]["test"][u]]
    with ProcessPoolExecutor(12) as ex:
        H = list(ex.map(digest, [i for _, i, _ in frames], chunksize=16)); G = list(ex.map(digest, [m for _, _, m in frames], chunksize=16))
    groups = defaultdict(list)
    for (u, i, _), h, g in zip(frames, H, G):
        groups[h].append((u, i, g))
    rows, drop = [], set()
    for v in groups.values():
        v.sort()
        for u, i, g in v[1:]:
            rows.append(dict(set=u, kept_set=v[0][0], kept=v[0][1], repeat=i, same_mask=g == v[0][2])); drop.add(i)
    R = pd.DataFrame(rows); R.to_csv(f"{OUT}/pairs.csv", index=False)
    print("frames per unseen set:", pd.Series([u for u, _, _ in frames]).value_counts().to_dict())
    print("repeats per set:", R.set.value_counts().to_dict(), "| across sets:", int((R.set != R.kept_set).sum()), "| same mask:", int(R.same_mask.sum()), "of", len(R))
    for P in "AB":
        T = {i for i, _ in S[P]["train"] + S[P].get("val", [])}
        with ProcessPoolExecutor(12) as ex:
            t = set(ex.map(digest, sorted(T), chunksize=16))
        seen = {h for (u, _, _), h in zip(frames, H) if u in (UA if P == "A" else UB)}
        print(f"Protocol {P}: exact copies between training/validation and unseen frames:", len(t & seen))
    D, W = [], []
    for P, sets in (("A", UA), ("B", UB)):
        jobs = {NAME[b]: (P, b, PLAIN, sets) for b in BASE}
        jobs["EMCAD-B2 (full training strategy)"] = (P, "plug_emcad_b2_sw_sdf_sa_swa", PLAIN, sets)
        jobs["Dual network"] = (P, DUAL, DPLAIN, sets); jobs["TGZ-Net"] = (P, DUAL, ZOOM, sets)
        with ProcessPoolExecutor(8) as ex:
            F = dict(zip(jobs, ex.map(load, jobs.values())))
        U = {n: [x[~x.name.isin(drop)] for x in fr] for n, fr in F.items()}
        for n in F:
            D.append(dict(protocol=P, model=n, **{f"{c}_{k}": mean(X[n], sets, c) for c in METRICS for k, X in (("all", F), ("unique", U))}))
        for k, X in (("all", F), ("unique", U)):
            for n in F:
                if n == "TGZ-Net":
                    continue
                ps, gain = [], []
                for x, y in zip(X["TGZ-Net"], X[n]):
                    j = x[~x.gt_empty].merge(y[~y.gt_empty], on=["set", "name"], suffixes=("_o", "_b"))
                    ps.append(wilcoxon(j.dice_o, j.dice_b).pvalue); gain.append((j.dice_o - j.dice_b).mean())
                W.append(dict(protocol=P, frames=k, n=len(j), model=n, gain=np.mean(gain), largest_p=max(ps)))
    D, W = pd.DataFrame(D), pd.DataFrame(W); D.to_csv(f"{OUT}/dice.csv", index=False); W.to_csv(f"{OUT}/wilcoxon.csv", index=False)
    D["change"] = D.dice_unique - D.dice_all
    print(D[["protocol", "model", "dice_all", "dice_unique", "change"]].round(4).to_string(index=False))
    print("largest absolute change of mean Dice:", round(D.change.abs().max(), 5))
    for P in "AB":
        d = D[D.protocol == P].set_index("model")
        print(P, "TGZ-Net best without repeats on:", [c for c, f in METRICS.items() if f(d[f"{c}_unique"]) == d.loc["TGZ-Net", f"{c}_unique"]])
        for k in ("all", "unique"):
            w = W[(W.protocol == P) & (W.frames == k)]; b = w[w.model != "Dual network"].sort_values("largest_p").iloc[-1]; q = w[w.model == "Dual network"].iloc[0]
            print(f"  {k:6s} n={b.n} largest p over the baselines {b.largest_p:.2e} ({b.model}), gain {b.gain:+.4f} | dual network {q.largest_p:.2e}, gain {q.gain:+.4f}")


if __name__ == "__main__":
    main()
