"""Generality test: self-guided foveated zoom on a SINGLE model (no training).
Pass 1: p = model(x). Pass 2: q = unwarp(model(warp(x))) with the warp built from p. Output: mean(p, q).
Control: with an identity warp the output equals p, so any change comes from the zoom alone.
usage: python scripts/exp/fovea_single.py RUN BASE [A_REF M_MAX DIL K]   (A_REF 0 = extent rule, share 0.8 of the axis)"""
import json, os, sys
import torch, torch.nn.functional as F
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, f'{ROOT}/src'); sys.path.insert(0, f'{ROOT}/scripts')
from certipolyp.baselines.registry import build
from certipolyp.data.dataset import load_split
from certipolyp.engine.trainer import evaluate
from certipolyp.models.fovea import fovea_grids, warp
from run_data import summarise, UNSEEN

run, base = sys.argv[1], int(sys.argv[2])
aref, mmax, dil, kb = (float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (0.05, 2.0, 65, 17)
s = json.load(open(run + '/summary.json'))
proto = s.get('protocol', 'A'); S = load_split(f'{ROOT}/splits/protocol_{proto}.json')
SETS = UNSEEN if proto == 'A' else [u for u in UNSEEN if u != 'CVC-ClinicDB']
m = build(s['model']); m.load_state_dict(torch.load(f"{run}/{s['selected']}", map_location='cpu')); m = m.cuda().eval()
p_ = m.predict


def logit(p):
    p = p.clamp(1e-6, 1 - 1e-6)
    return torch.log(p) - torch.log1p(-p)


def pred(x, tau=None):
    p = torch.sigmoid(F.interpolate(p_(x).float(), size=x.shape[-2:], mode='bilinear', align_corners=False))
    gw, gu = fovea_grids(p, aref or None, mmax, k=kb, dil=dil)
    q = torch.sigmoid(F.interpolate(p_(warp(x, gw)).float(), size=x.shape[-2:], mode='bilinear', align_corners=False))
    return logit((p + warp(q, gu)) / 2)


out = {}
with torch.no_grad():
    for tag, fn in (('base', p_), ('zoom', pred)):
        d = f'{run}/fovself_base_{base}' if tag == 'base' else f'{run}/fovself_{base}_{aref}_{mmax}_d{dil}k{kb}'
        m.predict = fn; os.makedirs(d, exist_ok=True)
        for u in SETS:
            if not os.path.exists(f'{d}/{u}.csv'):
                evaluate(m, S['test'][u], f'{ROOT}/data/raw', size=base, per_image_csv=f'{d}/{u}.csv')
        if proto == 'A':
            out[tag] = {a: round(float(b), 4) for a, b in summarise(d).items()}
        else:
            import pandas as pd
            out[tag] = {'mdice': round(float(sum((f := pd.read_csv(f'{d}/{u}.csv'))[~f.gt_empty].dice.mean() for u in SETS) / len(SETS)), 4)}
print('RESULT', run, base, out, flush=True)
