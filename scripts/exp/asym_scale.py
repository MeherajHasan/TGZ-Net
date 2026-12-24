"""Test-time per-branch input scale for a trained dual model (Protocol A, 9 unseen sets).
usage: python scripts/exp/asym_scale.py RUN BASE FA FB   e.g. runs/A/dual_cnxf_sw_sdf_sa_swa/seed0 384 1 1.25
FA / FB = input-size factors (of BASE) for the PVT branch (a) and the ConvNeXt branch (b)."""
import json, os, sys
import torch, torch.nn.functional as F
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, f'{ROOT}/src'); sys.path.insert(0, f'{ROOT}/scripts')
from certipolyp.models.fovea import fuse_logit, fuse_tag
from certipolyp.baselines.registry import build
from certipolyp.data.dataset import load_split
from certipolyp.engine.trainer import evaluate
from run_data import summarise, UNSEEN

run, base, fa, fb = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
S = load_split(f'{ROOT}/splits/protocol_A.json'); s = json.load(open(run + '/summary.json'))
m = build(s['model']); m.load_state_dict(torch.load(f"{run}/{s['selected']}", map_location='cpu')); m = m.cuda().eval()


def br(predict, x, f):
    h = int(round(x.shape[-1] * f / 32) * 32)
    xi = x if h == x.shape[-1] else F.interpolate(x, size=(h, h), mode='bilinear', align_corners=False)
    return torch.sigmoid(F.interpolate(predict(xi).float(), size=x.shape[-2:], mode='bilinear', align_corners=False))


def pred(x, tau=None):
    return fuse_logit(br(m.a.predict, x, fa), br(m.b.predict, x, fb))


m.predict = pred
d = f'{run}/asym_{base}_{fa}_{fb}' + fuse_tag(); os.makedirs(d, exist_ok=True)
with torch.no_grad():
    for u in UNSEEN:
        evaluate(m, S['test'][u], f'{ROOT}/data/raw', size=base, per_image_csv=f'{d}/{u}.csv')
print('RESULT', run, base, fa, fb, {a: round(float(b), 4) for a, b in summarise(d).items()}, flush=True)
