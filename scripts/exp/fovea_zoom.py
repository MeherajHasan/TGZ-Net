"""No-training test of PVT-guided foveated zoom on a trained dual (PVT branch = guide, CNN branch = zoomed).
Supersedes fovea_falsify.py (kept for the logged 2026-12-20 runs).
usage: python scripts/exp/fovea_zoom.py RUN BASE [key=value ...]
keys: aref (0.05; 0 = extent rule: no area, only the share fill of the axis and mmax)  fill (0.8)
       mmax (2.0) dil (65) k (17) mmin (1.0, M below this -> no zoom) fb (1.0, extra CNN input scale)
      tlo (0) gamma (0 = plain mean; >0: Jacobian-weighted fusion, CNN weight clamp(J^gamma, 0.5, 1.5))
      mode (bilinear|bicubic image warp) logit (0|1: unwarp the CNN logit instead of its prob)
      sets (A9 = Protocol A unseen-9 / B unseen-8 | kvhalf = Kvasir val shrunk 0.5x, the clean tuning set)
Writes RUN/fov_<base>_<sets>_<keys>/ per-set CSVs."""
import json, os, sys
import torch, torch.nn.functional as F
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, f'{ROOT}/src'); sys.path.insert(0, f'{ROOT}/scripts')
from certipolyp.baselines.registry import build
from certipolyp.data.dataset import load_split
from certipolyp.engine.trainer import evaluate
from certipolyp.models.fovea import fovea_grids, warp, fuse_logit, fuse_tag
from run_data import summarise, UNSEEN
import pandas as pd

run, base = sys.argv[1], int(sys.argv[2])
D = dict(aref=0.05, mmax=2.0, dil=65, k=17, mmin=1.0, fb=1.0, tlo=0.0, gamma=0.0, mode='bilinear', logit=0, sets='A9', fill=0.80)
kv = dict(a.split('=', 1) for a in sys.argv[3:])
OFF = kv.pop('off', '0') == '1'   # off=1: plain dual (no zoom) on the same sets, as the control
for key, v in kv.items():
    D[key] = type(D[key])(v)
s = json.load(open(run + '/summary.json')); proto = s.get('protocol', 'A')
S = load_split(f'{ROOT}/splits/protocol_{proto}.json')
if D['sets'] == 'kvhalf':
    SETS = ['KvasirValHalf']
    pairs = {'KvasirValHalf': [[f'synth/kvasir_val_half/images/{os.path.basename(i)}',
                                f'synth/kvasir_val_half/masks/{os.path.basename(mk)}'] for i, mk in S['val']]}
    droot = f'{ROOT}/data'
else:
    SETS = UNSEEN if proto == 'A' else [u for u in UNSEEN if u != 'CVC-ClinicDB']
    pairs, droot = S['test'], f'{ROOT}/data/raw'
m = build(s['model']); m.load_state_dict(torch.load(f"{run}/{s['selected']}", map_location='cpu')); m = m.cuda().eval()
pa_, pb_ = m.a.predict, m.b.predict


def up(z, x):
    return F.interpolate(z.float(), size=x.shape[-2:], mode='bilinear', align_corners=False)


def pred(x, tau=None):
    pa = torch.sigmoid(up(pa_(x), x))
    if D.get('off'):
        return fuse_logit(pa, torch.sigmoid(up(pb_(x), x)))
    gw, gu, M, J = fovea_grids(pa, D['aref'] or None, D['mmax'], fill=D['fill'], k=D['k'], thr_lo=D['tlo'], dil=D['dil'], m_min=D['mmin'], extras=True)
    xw = warp(x, gw, mode=D['mode'])
    if D['fb'] != 1.0:
        h = int(round(x.shape[-1] * D['fb'] / 32) * 32)
        xw = F.interpolate(xw, size=(h, h), mode='bilinear', align_corners=False)
    zw = up(pb_(xw), x)
    pb = torch.sigmoid(warp(zw, gu)) if D['logit'] else warp(torch.sigmoid(zw), gu)
    wb = J.clamp_min(1e-3).pow(D['gamma']).clamp(0.5, 1.5) if D['gamma'] > 0 else None
    return fuse_logit(pa, pb, wb)


D['off'] = OFF
m.predict = pred
tag = '_'.join(f'{k}{v}' for k, v in sorted(kv.items()) if k != 'sets') + ('_off' if D['off'] else '')
d = f"{run}/fov_{base}_{D['sets']}_{tag.strip('_') or 'default'}" + fuse_tag(); os.makedirs(d, exist_ok=True)
with torch.no_grad():
    for u in SETS:
        if not os.path.exists(f'{d}/{u}.csv'):
            evaluate(m, pairs[u], droot, size=base, per_image_csv=f'{d}/{u}.csv')
md = lambda u: (f := pd.read_csv(f'{d}/{u}.csv'))[~f.gt_empty].dice.mean()
if D['sets'] == 'A9' and proto == 'A':
    res = {a: round(float(b), 4) for a, b in summarise(d).items()}
else:
    res = {'mdice': round(float(sum(md(u) for u in SETS) / len(SETS)), 4)}
print('RESULT', proto, D['sets'], run, base, tag.strip('_') or 'default', res, flush=True)
