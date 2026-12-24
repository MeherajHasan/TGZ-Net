"""Uniform evaluation for the paper tables: every test set of the run's protocol, one input size, per-image CSVs.
usage: python scripts/exp/eval_all.py SIZE [--as MODEL_NAME] [--tag TAG] RUN [RUN ...]
  --as : build MODEL_NAME and load the run's weights into it (e.g. plain-trained dual weights into the fov dual, whose
         zoom pathway is switched on at inference). Output: RUN/eval_full_s<SIZE>[_TAG]/<set>.csv. Existing CSVs are kept."""
import json, os, sys
import torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, f'{ROOT}/src')
from certipolyp.baselines.registry import build
from certipolyp.data.dataset import load_split
from certipolyp.engine.trainer import evaluate

args = sys.argv[1:]
size = int(args.pop(0))
as_name = tag = None
while args and args[0].startswith('--'):
    k = args.pop(0)
    if k == '--as':
        as_name = args.pop(0)
    elif k == '--tag':
        tag = args.pop(0)
for run in args:
    s = json.load(open(run + '/summary.json'))
    S = load_split(f"{ROOT}/splits/protocol_{s.get('protocol', 'A')}.json")
    d = f"{run}/eval_full_s{size}" + (f"_{tag}" if tag else "")
    todo = [u for u in S['test'] if not os.path.exists(f'{d}/{u}.csv')]
    if not todo:
        print('SKIP', run, flush=True); continue
    m = build(as_name or s['model'])
    m.load_state_dict(torch.load(f"{run}/{s.get('selected', 'best.pth')}", map_location='cpu'))
    m = m.cuda().eval(); os.makedirs(d, exist_ok=True)
    with torch.no_grad():
        for u in todo:
            evaluate(m, S['test'][u], f'{ROOT}/data/raw', size=size, per_image_csv=f'{d}/{u}.csv')
    print('DONE', run, d, flush=True)
