"""Screen the product-of-experts branch weight / bias on the clean tuning set (Kvasir-val-half, source domain only).
usage: python scripts/exp/fuse_screen.py   -> prints mean Dice per (w, b) over Protocol A seeds 0-2."""
import json, os, sys, itertools
import numpy as np, pandas as pd, torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, f'{ROOT}/src')
from certipolyp.baselines.registry import build
from certipolyp.data.dataset import load_split
from certipolyp.engine.trainer import evaluate
S = load_split(f'{ROOT}/splits/protocol_A.json')
pairs = [[f'synth/kvasir_val_half/images/{os.path.basename(i)}', f'synth/kvasir_val_half/masks/{os.path.basename(mk)}'] for i, mk in S['val']]
tmp = f'{ROOT}/runs/tmp_fuse_screen'; os.makedirs(tmp, exist_ok=True)
os.environ["FUSE"] = "poe"
rows = []
for s in (0, 1, 2):
    run = f'{ROOT}/runs/A/dual_cnxf_sw_sdf_sa_swa/seed{s}'
    m = build('dual_cnxf_fovd65a09p0_sw_sdf_sa_swa'); m.load_state_dict(torch.load(f"{run}/{json.load(open(run+'/summary.json'))['selected']}", map_location='cpu'))
    m = m.cuda().eval()
    for w, b in itertools.product((0.4, 0.5, 0.6, 0.7), (-1.0, -0.5, 0.0, 0.5, 1.0)):
        os.environ["FUSE_W"], os.environ["FUSE_B"] = str(w), str(b)
        p = f'{tmp}/s{s}_{w}_{b}.csv'
        with torch.no_grad():
            evaluate(m, pairs, f'{ROOT}/data', size=384, per_image_csv=p)
        d = pd.read_csv(p).query('not gt_empty')
        rows.append(dict(seed=s, w=w, b=b, dice=d.dice.mean(), mae=d.mae.mean(), dice_tb=d.dice_tb.mean()))
        print(rows[-1], flush=True)
R = pd.DataFrame(rows).groupby(['w', 'b'])[['dice', 'dice_tb', 'mae']].mean().round(4)
print(R.sort_values('dice', ascending=False).to_string())
