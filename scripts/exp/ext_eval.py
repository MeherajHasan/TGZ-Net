"""One evaluation of frozen checkpoints on PolypDB. usage: [FUSE=poe] python scripts/exp/ext_eval.py check|run JOB [JOB ...]
JOB = protocol:run_name[:build_name[:tag]]  -> runs/P/run/seedS/eval_ext_s384[_tag]/<set>.csv (existing files are never overwritten)"""
import json, os, sys, tempfile
import pandas as pd, torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); sys.path.insert(0, f"{ROOT}/src")
from certipolyp.baselines.registry import build
from certipolyp.engine.trainer import evaluate
mode, jobs = sys.argv[1], sys.argv[2:]
S = json.load(open(f"{ROOT}/splits/external_polypdb.json"))["test"]; Q = json.load(open(f"{ROOT}/splits/protocol_A.json"))["test"]
for j in jobs:
    P, run, name, tag = (j.split(":") + [None, None])[:4]
    for s in (0,) if mode == "check" else (0, 1, 2):
        r = f"{ROOT}/runs/{P}/{run}/seed{s}"; d = f"{r}/eval_ext_s384" + (f"_{tag}" if tag else ""); todo = [u for u in S if not os.path.exists(f"{d}/{u}.csv")]
        if mode == "run" and not todo:
            print("SKIP", j, s, flush=True); continue
        c = json.load(open(f"{r}/summary.json")); m = build(name or c["model"]); m.load_state_dict(torch.load(f"{r}/{c.get('selected', 'best.pth')}", map_location="cpu")); m = m.cuda().eval()
        with torch.no_grad():
            if mode == "check":
                with tempfile.TemporaryDirectory() as t:
                    evaluate(m, Q["ETIS-LaribPolypDB"], f"{ROOT}/data/raw", size=384, per_image_csv=f"{t}/x.csv"); a = pd.read_csv(f"{t}/x.csv")
                b = pd.read_csv(f"{r}/eval_full_s384" + (f"_{tag}" if tag else "") + "/ETIS-LaribPolypDB.csv")
                print("CHECK", j, "largest Dice difference", (a.set_index("name").dice - b.set_index("name").dice).abs().max(), flush=True)
            else:
                os.makedirs(d, exist_ok=True)
                for u in todo:
                    evaluate(m, S[u], f"{ROOT}/data/raw", size=384, per_image_csv=f"{d}/{u}.csv")
                print("DONE", j, s, flush=True)
        del m; torch.cuda.empty_cache()
