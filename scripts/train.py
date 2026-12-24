"""Train + evaluate one model under one protocol/seed. Writes runs/<protocol>/<model>/seed<k>/{summary.json,per_image/*.csv}.
Example: python scripts/train.py --model polyp_pvt --protocol A --seed 0
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch  # noqa: E402

from certipolyp.baselines.registry import build, check_pretrained  # noqa: E402
from certipolyp.data.dataset import load_split  # noqa: E402
from certipolyp.engine.trainer import evaluate, fit  # noqa: E402
from certipolyp.utils.misc import complexity, dump_json, seed_all  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--protocol", choices=["A", "B"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation steps (effective batch = bs*accum)")
    ap.add_argument("--neg_p", type=float, default=0.0, help="prob. of replacing a training frame by a polyp-free crop")
    ap.add_argument("--tag", default="", help="suffix for the run directory name")
    ap.add_argument("--init", default="", help="state_dict to start from (e.g. a trained dual for zoom fine-tuning)")
    ap.add_argument("--data", default=os.path.join(ROOT, "data/raw"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs"))
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    # WSL/Windows silently spills VRAM to host RAM (100x slowdown); cap memory so we get a clean OOM instead.
    torch.cuda.set_per_process_memory_fraction(0.92)
    seed_all(a.seed)
    S = load_split(os.path.join(ROOT, f"splits/protocol_{a.protocol}.json"))
    out = os.path.join(a.out, a.protocol, a.model + a.tag, f"seed{a.seed}")
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "train_log.jsonl"), "a")

    def log(r):
        logf.write(json.dumps(r) + "\n")
        logf.flush()

    model = build(a.model)
    check_pretrained(model, a.model)
    if a.init:
        print("init from", a.init, model.load_state_dict(torch.load(a.init, map_location="cpu"), strict=False))
    model = model.cuda()
    t0 = time.time()
    fit_info = fit(model, S["train"], S["val"], a.data, out, epochs=a.epochs, bs=a.bs, lr=a.lr, seed=a.seed, accum=a.accum, log=log, neg_p=a.neg_p)
    train_min = (time.time() - t0) / 60
    results = {name: evaluate(model, pairs, a.data, per_image_csv=os.path.join(out, "per_image", f"{name}.csv"))
               for name, pairs in S["test"].items()}
    summ = dict(model=a.model, tag=a.tag, neg_p=a.neg_p, protocol=a.protocol, seed=a.seed, epochs=a.epochs, bs=a.bs, accum=a.accum, lr=a.lr,
                train_minutes=round(train_min, 1), complexity=complexity(model), results=results,
                **{k: v for k, v in fit_info.items() if k != "history"})
    dump_json(summ, os.path.join(out, "summary.json"))
    print(json.dumps({k: round(v["dice"], 4) for k, v in results.items()}))
    print("complexity", summ["complexity"])


if __name__ == "__main__":
    main()
