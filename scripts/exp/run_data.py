"""Shared by the evaluation and statistics scripts: test sets, run names, display names, and reading of the per-frame results."""
import os
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
UA = ["CVC-ClinicDB", "CVC-ColonDB", "ETIS-LaribPolypDB"] + [f"PolypGen-C{i}" for i in range(1, 7)]
UB = UA[1:]
SHORT = {"CVC-ClinicDB": "CVC-ClinicDB", "CVC-ColonDB": "CVC-ColonDB", "ETIS-LaribPolypDB": "ETIS-LaribPolypDB",
         **{f"PolypGen-C{i}": f"PolypGen Center {i}" for i in range(1, 7)}}
PARAMS = {"unet": 31.04, "unetpp": 9.16, "pranet": 32.55, "polyp_pvt": 25.11, "pvt_cascade": 35.27, "emcad_b0": 3.92,
          "emcad_b2": 26.76, "meganet": 29.27, "cfanet": 25.83, "segformer_b0": 3.71, "polyp_pvt_sa_swa": 25.11,
          "plug_emcad_b2_sa_swa": 26.76, "plug_emcad_b2_x43_sw_sdf_sa_swa": 17.25, "plug_emcad_b2_cnxf_sw_sdf_sa_swa": 5.82,
          "dual_cnxf_sw_sdf_sa_swa": 23.06, "dual_cnxf_sdlora_sw_sdf_sa_swa": 22.50}
NAME = {"unet": "UNet", "unetpp": "UNet++", "pranet": "PraNet", "polyp_pvt": "Polyp-PVT", "pvt_cascade": "PVT-CASCADE",
        "emcad_b0": "EMCAD-B0", "emcad_b2": "EMCAD-B2", "meganet": "MEGANet", "cfanet": "CFANet", "segformer_b0": "SegFormer-B0",
        "polyp_pvt_sa_swa": "Polyp-PVT (our augmentation)", "plug_emcad_b2_sa_swa": "EMCAD-B2 (our augmentation)"}
BASE = ["unet", "unetpp", "pranet", "cfanet", "meganet", "segformer_b0", "emcad_b0", "pvt_cascade", "emcad_b2", "polyp_pvt",
        "plug_emcad_b2_sa_swa", "polyp_pvt_sa_swa"]
DUAL, LORA = "dual_cnxf_sw_sdf_sa_swa", "dual_cnxf_sdlora_sw_sdf_sa_swa"


def per_seed(P, model, sub, sets):
    """list of per-seed DataFrames (GT-positive rows, with 'set') or None if any seed/set is missing."""
    out = []
    for s in (0, 1, 2):
        run = f"{ROOT}/runs/{P}/{model}/seed{s}"
        subs = [sub] if isinstance(sub, str) else sub
        d = next((f"{run}/{x}" for x in subs if all(os.path.exists(f"{run}/{x}/{u}.csv") for u in sets)), None)
        if d is None:
            return None
        out.append(pd.concat([pd.read_csv(f"{d}/{u}.csv").assign(set=u) for u in sets]).query("~gt_empty"))
    return out


def stat(frames, sets, col="dice", small=False):
    if frames is None:
        return ""
    v = []
    for f in frames:
        if small:
            v.append(f[f.gt_area < 0.01][col].mean())
        else:
            v.append(np.mean([f[f.set == u][col].mean() for u in sets]))
    return f"{np.mean(v):.4f} ± {np.std(v):.4f}"


PLAIN = ["eval_full_s384", "eval_s384", "fovself_base_384"]
# final fusion rule of TGZ-Net = product of experts (sum of branch logits): every dual-network row uses it ("poe" dirs)
DPLAIN = ["eval_full_s384_poe"]
ZOOM = ["eval_full_s384_extpoe"]

UNSEEN = UA


def summarise(d):
    """averages of one folder of per-frame results on the nine unseen sets of Protocol A"""
    pis = [pd.read_csv(os.path.join(d, f"{u}.csv")).assign(set=u) for u in UNSEEN]
    pos = [p[~p.gt_empty] for p in pis]
    allpos = pd.concat(pos)
    emp = pd.concat([p[p.gt_empty] for p in pis if p.set.iloc[0].startswith("PolypGen")])
    return dict(mdice=np.mean([p.dice.mean() for p in pos]), miou=np.mean([p.iou.mean() for p in pos]),
                small=allpos[allpos.gt_area < 0.01].dice.mean(), miss=(allpos.dice < 0.05).mean(),
                empty_fp=(~emp.pred_empty).mean() if len(emp) else float("nan"))
