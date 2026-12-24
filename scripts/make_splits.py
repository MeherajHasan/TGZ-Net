"""Build fixed, reproducible split files for Protocol A (Kvasir-only DG) and Protocol B (PraNet benchmark).

Paths in the JSON are relative to the data root (data/raw). Protocol A carves train/val/calib from PraNet's
Kvasir-900 (stratified by polyp area; near-duplicate pairs kept on the same side), so Kvasir-100 stays the
standard in-domain test set.
Usage: python -I scripts/make_splits.py data/raw splits
"""
import glob
import json
import os
import re
import sys

import numpy as np
from PIL import Image

RAW, OUT = sys.argv[1], sys.argv[2]
SEED, N_VAL, N_CAL = 2026, 80, 100


def rel(p):
    return os.path.relpath(p, RAW)


def pairs_from(img_dir, mask_dir, pattern="*"):
    out = []
    for p in sorted(glob.glob(os.path.join(img_dir, pattern))):
        stem = os.path.splitext(os.path.basename(p))[0]
        cands = [stem, stem.rstrip("]")]  # PolypGen C3 has one image named "...00489].jpg" with mask "...00489_mask.jpg"
        m = [f for c in cands for f in glob.glob(os.path.join(mask_dir, glob.escape(c) + ".*"))
             + glob.glob(os.path.join(mask_dir, glob.escape(c) + "_mask.*"))]
        if m:
            out.append([rel(p), rel(m[0])])
        else:
            print("WARNING unmatched image:", rel(p))
    return out


def dhash(path):
    a = np.asarray(Image.open(path).convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()


def fg_frac(path):
    return float((np.asarray(Image.open(path).convert("L")) > 127).mean())


def main():
    os.makedirs(OUT, exist_ok=True)
    tr = os.path.join(RAW, "PraNet/TrainDataset")
    allp = pairs_from(f"{tr}/image", f"{tr}/masks")
    kv = [p for p in allp if not re.fullmatch(r"\d+\.png", os.path.basename(p[0]))]
    cl = [p for p in allp if re.fullmatch(r"\d+\.png", os.path.basename(p[0]))]
    assert len(kv) == 900 and len(cl) == 550, (len(kv), len(cl))

    # group near-duplicates (union-find on dHash Hamming <= 6)
    H = np.stack([dhash(os.path.join(RAW, p[0])) for p in kv])
    D = (H[:, None, :] != H[None, :, :]).sum(-1)
    parent = list(range(len(kv)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.where(np.triu(D <= 6, 1))):
        parent[find(i)] = find(j)
    groups = {}
    for i in range(len(kv)):
        groups.setdefault(find(i), []).append(i)
    groups = list(groups.values())

    # stratify groups by polyp-area quintile, then round-robin into calib / val / train
    area = np.array([fg_frac(os.path.join(RAW, p[1])) for p in kv])
    g_area = np.array([area[g].mean() for g in groups])
    q = np.digitize(g_area, np.quantile(g_area, [0.2, 0.4, 0.6, 0.8]))
    rng = np.random.default_rng(SEED)
    calib, val, train = [], [], []
    for b in range(5):
        idx = [i for i in np.where(q == b)[0]]
        rng.shuffle(idx)
        for gi in idx:
            g = groups[gi]
            if len(calib) < N_CAL * (b + 1) / 5:
                calib += g
            elif len(val) < N_VAL * (b + 1) / 5:
                val += g
            else:
                train += g
    take = lambda ids: [kv[i] for i in sorted(ids)]

    te = os.path.join(RAW, "PraNet/TestDataset")
    test_std = {d: pairs_from(f"{te}/{d}/images", f"{te}/{d}/masks")
                for d in ["Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "CVC-300", "ETIS-LaribPolypDB"]}
    pg = {f"PolypGen-C{c}": pairs_from(f"{RAW}/PolypGen/data_C{c}/images_C{c}", f"{RAW}/PolypGen/data_C{c}/masks_C{c}")
          for c in range(1, 7)}

    A = dict(protocol="A", note="train on Kvasir only; ClinicDB = PraNet train 550 + test 62 (all 612 frames)",
             train=take(train), val=take(val), calib=take(calib),
             test={"Kvasir": test_std["Kvasir"], "CVC-ClinicDB": cl + test_std["CVC-ClinicDB"],
                   "CVC-ColonDB": test_std["CVC-ColonDB"], "CVC-300": test_std["CVC-300"],
                   "ETIS-LaribPolypDB": test_std["ETIS-LaribPolypDB"], **pg})
    B = dict(protocol="B", note="standard PraNet split; no val (fixed epoch budget, last checkpoint)",
             train=kv + cl, val=[], calib=[], test={**test_std, **pg})
    assert [len(v) for v in pg.values()] == [256, 301, 457, 227, 208, 88], [len(v) for v in pg.values()]
    for name, S in [("protocol_A.json", A), ("protocol_B.json", B)]:
        json.dump(S, open(os.path.join(OUT, name), "w"), indent=0)
        print(name, {k: len(v) for k, v in S.items() if isinstance(v, list)}, {k: len(v) for k, v in S["test"].items()})
    print("dup groups >1:", sum(len(g) > 1 for g in groups), "| area median train/val/calib:",
          [round(float(np.median(area[ids])) * 100, 2) for ids in (train, val, calib)])


if __name__ == "__main__":
    main()
