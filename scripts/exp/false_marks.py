"""False marks on the unseen frames without a polyp (all from PolypGen, the same frames in both protocols). Inference only.
Per network, protocol and seed: does the mask mark at least one pixel, and which share of the frame does it mark?
Same input size, precision, resizing and threshold as certipolyp.engine.trainer.evaluate. Every result is compared with the
saved per-frame file of the paper (column pred_empty).
usage: python scripts/exp/false_marks.py   -> runs/analysis/false_marks/{frames,summary}.csv"""
import contextlib, io, json, os, sys, time
os.environ["FUSE"] = "poe"
import numpy as np, pandas as pd, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    from run_data import ROOT, UA, UB, NAME, BASE, DUAL
sys.path.insert(0, f"{ROOT}/src")
from certipolyp.baselines.registry import build
from certipolyp.data.dataset import PolypDataset, load_split
from certipolyp.engine.trainer import eval_collate

OUT = f"{ROOT}/runs/analysis/false_marks"
FULL = "plug_emcad_b2_sw_sdf_sa_swa"
JOBS = [(NAME[b], b, None, "eval_full_s384") for b in BASE] + [("EMCAD-B2 (full training strategy)", FULL, None, "eval_full_s384")] * os.path.exists(f"{ROOT}/runs/B/{FULL}/seed2/eval_full_s384/{UB[-1]}.csv") + [("Dual network (no zoom)", DUAL, None, "eval_full_s384_poe"),
        ("TGZ-Net (ours)", DUAL, "dual_cnxf_fovd65e80m20p0_sw_sdf_sa_swa", "eval_full_s384_extpoe")]


def main():
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    ref = pd.concat([pd.read_csv(f"{ROOT}/runs/A/{DUAL}/seed0/eval_full_s384_extpoe/{u}.csv").assign(set=u) for u in UA])
    empty = ref[ref.gt_empty].set_index("name")["set"].to_dict()
    S = {P: load_split(f"{ROOT}/splits/protocol_{P}.json") for P in "AB"}
    pairs = [p for u in UA for p in S["A"]["test"][u] if p[0] in empty]
    assert sorted(p[0] for u in UB for p in S["B"]["test"][u] if p[0] in empty) == sorted(p[0] for p in pairs) == sorted(empty)
    print("frames without a polyp:", len(pairs), pd.Series(empty.values()).value_counts().to_dict(), flush=True)
    dl = torch.utils.data.DataLoader(PolypDataset(pairs, f"{ROOT}/data/raw", size=384, train=False), batch_size=8, num_workers=8, collate_fn=eval_collate)
    data = [(x, [tuple(f.shape) for f in full], names) for x, _, full, names in dl if not any(f.any() for f in full)]
    assert sum(len(n) for _, _, n in data) == len(pairs)
    rows, bad = [], 0
    for P in "AB":
        for label, m, as_name, sub in JOBS:
            for s in (0, 1, 2):
                run = f"{ROOT}/runs/{P}/{m}/seed{s}"; J = json.load(open(run + "/summary.json"))
                net = build(as_name or J["model"]); net.load_state_dict(torch.load(f"{run}/{J.get('selected', 'best.pth')}", map_location="cpu")); net = net.cuda().eval()
                saved = pd.concat([pd.read_csv(f"{run}/{sub}/{u}.csv") for u in sorted(set(empty.values()))]).set_index("name").pred_empty
                with torch.no_grad():
                    for x, shapes, names in data:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            z = net.predict(x.cuda()).float()
                        for j, (hw, n) in enumerate(zip(shapes, names)):
                            p = torch.sigmoid(F.interpolate(z[j:j + 1], size=hw, mode="bilinear", align_corners=False)).half() > 0.5
                            k = int(p.sum()); bad += (k == 0) != bool(saved[n])
                            rows.append((P, label, s, empty[n], n, k, k / (hw[0] * hw[1])))
                del net
        print(P, "done", round(time.time() - t0), "s", flush=True)
    R = pd.DataFrame(rows, columns=["protocol", "model", "seed", "set", "name", "pixels", "share"]); R.to_csv(f"{OUT}/frames.csv", index=False)
    print("disagreements with the saved results:", bad, "of", len(R))
    g = R.assign(marked=R.pixels > 0, over1=R.share > 0.01).groupby(["protocol", "model", "seed"], sort=False)[["marked", "over1", "share"]].mean().mul(100)
    T = g.groupby(level=[0, 1], sort=False).agg(["mean", lambda v: v.std(ddof=0)]); T.columns = ["marked", "marked_sd", "over1", "over1_sd", "share", "share_sd"]
    T.to_csv(f"{OUT}/summary.csv"); print(T.round(2).to_string())


if __name__ == "__main__":
    main()
