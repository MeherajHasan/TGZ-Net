"""PolypDB as a final external test: extract Vietnam and Sweden, pair images with masks, remove copies of
every image used in this project. usage: python scripts/exp/ext_prepare.py  -> splits/external_polypdb.json, runs/analysis/ext_audit.csv"""
import glob, hashlib, json, os, zipfile
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); RAW = f"{ROOT}/data/raw"; P = f"{RAW}/PolypDB"
KEEP = ("PolypDB/PolypDB_center_wise/BKAI/", "PolypDB/PolypDB_center_wise/Karolinska/")


def feat(p):
    im = cv2.imread(p); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    d = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(int); t = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(float).ravel()
    return (d[:, 1:] > d[:, :-1]).ravel(), (t - t.mean()) / (t.std() + 1e-9), hashlib.md5(im.tobytes()).hexdigest(), im.shape[:2]


def mask_info(p):
    m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    return m.shape, float((m > 127).mean()), float(((m > 10) & (m < 245)).mean())


def main():
    with zipfile.ZipFile(f"{P}/PolypDB.zip") as z:
        for i in z.infolist():
            if i.filename.startswith(KEEP) and not i.is_dir() and not os.path.basename(i.filename).startswith("."):
                q = os.path.realpath(f"{P}/{i.filename}"); assert q.startswith(os.path.realpath(P) + "/")
                if not os.path.exists(q):
                    z.extract(i, P)
    rows = []
    for d in sorted(glob.glob(f"{P}/PolypDB/PolypDB_center_wise/*/*/images")):
        c, l = d.split("/")[-3:-1]; ms = {os.path.splitext(f)[0]: f for f in os.listdir(d.replace("/images", "/masks"))}; im = sorted(os.listdir(d))
        lost = [f for f in im if os.path.splitext(f)[0] not in ms]; print(c, l, "images", len(im), "masks", len(ms), "without mask:", lost)
        rows += [dict(set=f"{c}-{l}", image=os.path.relpath(f"{d}/{f}", RAW), mask=os.path.relpath(f"{d.replace('/images', '/masks')}/{ms[os.path.splitext(f)[0]]}", RAW)) for f in im if f not in lost]
    R = pd.DataFrame(rows); old = sorted({i for k in "AB" for v in [json.load(open(f"{ROOT}/splits/protocol_{k}.json"))] for l in [v["train"], v.get("val", []), v.get("calib", []), *v["test"].values()] for i, _ in l})
    with ProcessPoolExecutor(12) as ex:
        A = list(ex.map(feat, [f"{RAW}/{i}" for i in old], chunksize=16)); N = list(ex.map(feat, [f"{RAW}/{i}" for i in R.image], chunksize=16)); M = list(ex.map(mask_info, [f"{RAW}/{i}" for i in R["mask"]], chunksize=16))
    H, HN = np.array([a[0] for a in A]).astype(int), np.array([a[0] for a in N]).astype(int); T, TN = np.array([a[1] for a in A]), np.array([a[1] for a in N])
    near = lambda H1, T1, H2, T2: ((H1 @ (1 - H2.T) + (1 - H1) @ H2.T) <= 6) & (T1 @ T2.T / 1024 >= 0.95)
    X = near(HN, TN, H, T); R["copy_of_ours"] = X.any(1); R["example"] = [old[x.argmax()] if x.any() else "" for x in X]; md = {a[2] for a in A}; R["exact_copy"] = [n[2] in md for n in N]
    W = near(HN, TN, HN, TN); np.fill_diagonal(W, False); R["near_copies_inside"] = W.sum(1); s = [n[2] for n in N]; R["exact_inside"] = pd.Series(s).duplicated().to_numpy()
    R["h"], R["w"] = zip(*[n[3] for n in N]); R["mask_ok"] = [n[3] == m[0] for n, m in zip(N, M)]; R["area"] = [m[1] for m in M]; R["nonbinary"] = [m[2] for m in M]
    os.makedirs(f"{ROOT}/runs/analysis", exist_ok=True); R.to_csv(f"{ROOT}/runs/analysis/ext_audit.csv", index=False)
    print(len(old), "images of this project compared")
    print(R.groupby("set").agg(n=("image", "size"), copies=("copy_of_ours", "sum"), exact=("exact_copy", "sum"), exact_inside=("exact_inside", "sum"), near_inside=("near_copies_inside", lambda v: (v > 0).sum()),
          mask_size_ok=("mask_ok", "sum"), empty=("area", lambda v: (v == 0).sum()), median_area=("area", "median"), below1=("area", lambda v: ((v > 0) & (v < .01)).sum()), nonbinary=("nonbinary", "max")).round(4).to_string())
    print("sizes:", R.groupby(["w", "h"]).size().sort_values(ascending=False).head(8).to_dict()); print(R[R.copy_of_ours][["image", "example"]].head(20).to_string())
    G = R[~R.copy_of_ours]; json.dump(dict(note="docs/external_test_plan.md", test={k: g[["image", "mask"]].values.tolist() for k, g in G.groupby("set")}), open(f"{ROOT}/splits/external_polypdb.json", "w"), indent=0)


if __name__ == "__main__":
    main()
