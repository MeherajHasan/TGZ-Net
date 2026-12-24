"""Dataset audit: sizes, mask quality, polyp-size stats, colour shift, near-duplicate / leakage detection.
Usage: python -I scripts/data_audit.py <data/raw dir> <out.json>
"""
import sys, os, json, glob, re
from multiprocessing import Pool
import numpy as np
from PIL import Image
from scipy import ndimage

RAW, OUT = sys.argv[1], sys.argv[2]


def sets():
    S = {}
    k = RAW + "/Kvasir-SEG"
    S["KvasirSEG_full"] = [(p, f"{k}/masks/{os.path.basename(p)}") for p in sorted(glob.glob(f"{k}/images/*.jpg"))]
    tr = RAW + "/PraNet/TrainDataset"
    imgs = sorted(glob.glob(f"{tr}/image/*.png"))
    S["PN_train_Clinic"] = [(p, f"{tr}/masks/{os.path.basename(p)}") for p in imgs if re.fullmatch(r"\d+\.png", os.path.basename(p))]
    S["PN_train_Kvasir"] = [(p, f"{tr}/masks/{os.path.basename(p)}") for p in imgs if not re.fullmatch(r"\d+\.png", os.path.basename(p))]
    for d in ["Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "CVC-300", "ETIS-LaribPolypDB"]:
        b = f"{RAW}/PraNet/TestDataset/{d}"
        S["PN_test_" + d] = [(p, f"{b}/masks/{os.path.basename(p)}") for p in sorted(glob.glob(f"{b}/images/*"))]
    for c in range(1, 7):
        b = f"{RAW}/PolypGen/data_C{c}"
        pairs = []
        for p in sorted(glob.glob(f"{b}/images_C{c}/*.jpg")):
            stem = os.path.splitext(os.path.basename(p))[0]
            m = glob.glob(f"{b}/masks_C{c}/{stem}_mask.*") + glob.glob(f"{b}/masks_C{c}/{stem}.*")
            pairs.append((p, m[0] if m else None))
        S[f"PolypGen_C{c}"] = pairs
    return S


def dhash(g):  # g: PIL gray
    a = np.asarray(g.resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).ravel())


def one(args):
    ip, mp = args
    im = Image.open(ip).convert("RGB")
    w, h = im.size
    small = np.asarray(im.resize((128, 128), Image.BILINEAR), dtype=np.float32)
    g = im.convert("L")
    thumb = np.asarray(g.resize((32, 32), Image.BILINEAR), dtype=np.float32).ravel()
    r = dict(w=w, h=h, mean=small.reshape(-1, 3).mean(0).tolist(), std=small.reshape(-1, 3).std(0).tolist(),
             dark=float((small.max(-1) < 20).mean()), hash=dhash(g).tolist(), thumb=thumb.tolist())
    if mp is None or not os.path.exists(mp):
        r["mask"] = None
        return r
    m = np.asarray(Image.open(mp).convert("L"))
    r["mask_size_match"] = m.shape == (h, w)
    r["nonbinary"] = float(((m > 10) & (m < 245)).mean())
    fg = m > 127
    r["fg"] = float(fg.mean())
    lab, n = ndimage.label(fg)
    if n:
        sizes = np.bincount(lab.ravel())[1:]
        n = int((sizes >= 0.0005 * fg.size).sum())  # ignore specks
    r["ncomp"] = n
    r["mask"] = True
    return r


def main():
    S = sets()
    flat = [(k, p) for k, v in S.items() for p in v]
    with Pool(12) as pool:
        res = pool.map(one, [p for _, p in flat], chunksize=16)
    names, H, T = [], [], []
    summ = {}
    by = {}
    for (k, (ip, mp)), r in zip(flat, res):
        by.setdefault(k, []).append(r)
        names.append((k, os.path.basename(ip)))
        H.append(r["hash"]); T.append(r["thumb"])
    for k, rs in by.items():
        ws = np.array([r["w"] for r in rs]); hs = np.array([r["h"] for r in rs])
        fg = np.array([r["fg"] for r in rs if r.get("mask")])
        nc = np.array([r["ncomp"] for r in rs if r.get("mask")])
        res_u = {}
        for a, b in zip(ws, hs):
            res_u[f"{a}x{b}"] = res_u.get(f"{a}x{b}", 0) + 1
        summ[k] = dict(
            n=len(rs), missing_mask=sum(1 for r in rs if not r.get("mask")),
            top_res=sorted(res_u.items(), key=lambda x: -x[1])[:3], n_res=len(res_u),
            mask_size_mismatch=sum(1 for r in rs if r.get("mask") and not r["mask_size_match"]),
            nonbinary_px_pct=round(100 * float(np.mean([r["nonbinary"] for r in rs if r.get("mask")])), 3),
            fg_pct_median=round(100 * float(np.median(fg)), 2), fg_pct_p10=round(100 * float(np.percentile(fg, 10)), 2),
            fg_pct_p90=round(100 * float(np.percentile(fg, 90)), 2),
            small_lt1pct=round(100 * float((fg < 0.01).mean()), 1), large_gt30pct=round(100 * float((fg > 0.30).mean()), 1),
            empty_mask=int((fg == 0).sum()), multi_polyp_pct=round(100 * float((nc > 1).mean()), 1),
            rgb_mean=[round(x, 1) for x in np.mean([r["mean"] for r in rs], 0)],
            rgb_std=[round(x, 1) for x in np.mean([r["std"] for r in rs], 0)],
            dark_border_pct=round(100 * float(np.mean([r["dark"] for r in rs])), 1))
    # near-duplicate detection: dHash hamming <= 6 AND 32x32 thumb correlation >= 0.95
    H = np.unpackbits(np.array(H, dtype=np.uint8), axis=1).astype(np.uint8)
    T = np.array(T, dtype=np.float32)
    T = (T - T.mean(1, keepdims=True)) / (T.std(1, keepdims=True) + 1e-6)
    keys = [k for k, _ in names]
    N = len(names)
    pairs = {}
    examples = {}
    nn_dist = {}
    for i0 in range(0, N, 512):
        Hi = H[i0:i0 + 512].astype(np.int16)
        D = (Hi[:, None, :] != H[None, :, :]).sum(-1)
        C = T[i0:i0 + 512] @ T.T / T.shape[1]
        for a in range(D.shape[0]):
            i = i0 + a
            js = np.where((D[a] <= 6) & (C[a] >= 0.95))[0]
            for j in js:
                if j <= i:
                    continue
                kk = tuple(sorted((keys[i], keys[j])))
                pairs[kk] = pairs.get(kk, 0) + 1
                examples.setdefault(kk, []).append((names[i][1], names[j][1], int(D[a, j]), round(float(C[a, j]), 3)))
    # leakage: fraction of each test set whose nearest neighbour in its training pool is a near-duplicate
    def leak(test, pool):
        ti = [i for i, k in enumerate(keys) if k == test]; pi = [i for i, k in enumerate(keys) if k in pool]
        C = T[ti] @ T[pi].T / T.shape[1]
        D = (H[ti][:, None, :] != H[pi][None, :, :]).sum(-1)
        hit = ((D <= 6) & (C >= 0.95)).any(1)
        return dict(n=len(ti), near_dup_pct=round(100 * float(hit.mean()), 1), median_max_corr=round(float(np.median(C.max(1))), 3))
    TRAIN_B = {"PN_train_Clinic", "PN_train_Kvasir"}
    leakage = {t: leak(t, TRAIN_B) for t in summ if t.startswith("PN_test") or t.startswith("PolypGen")}
    leakage_A = {t: leak(t, {"PN_train_Kvasir"}) for t in summ if t.startswith("PN_test") or t.startswith("PolypGen")}
    # Kvasir split cross-check: PraNet Kvasir test vs official Kvasir-SEG val.txt
    val = set(open(RAW + "/Kvasir-SEG/val.txt").read().split())
    pn_test = {os.path.splitext(n)[0] for k, n in names if k == "PN_test_Kvasir"}
    pn_train = {os.path.splitext(n)[0] for k, n in names if k == "PN_train_Kvasir"}
    full = {os.path.splitext(n)[0] for k, n in names if k == "KvasirSEG_full"}
    kv = dict(pn_test_in_full=len(pn_test & full), pn_train_in_full=len(pn_train & full),
              pn_test_and_official_val=len(pn_test & val), pn_train_and_official_val=len(pn_train & val))
    json.dump(dict(summary=summ, dup_pairs={" | ".join(k): v for k, v in pairs.items()},
                   dup_examples={" | ".join(k): v[:4] for k, v in examples.items()},
                   leakage_protocolB=leakage, leakage_protocolA=leakage_A, kvasir_split=kv), open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
