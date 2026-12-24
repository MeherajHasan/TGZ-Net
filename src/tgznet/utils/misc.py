import json
import os
import random

import numpy as np
import torch


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def dump_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


@torch.no_grad()
def complexity(model, size=352, device="cuda"):
    """Params (M) and GMACs at 1x3xSxS via torch's FlopCounterMode (counts conv/mm/bmm/SDPA; GMACs = FLOPs/2).
    Latency/FPS is measured separately on an idle GPU by scripts/exp/bench384.py."""
    from torch.utils.flop_counter import FlopCounterMode

    if hasattr(model, "fuse"):  # report the deployed (re-parameterised) network, without touching the trained one
        import copy
        model = copy.deepcopy(model).fuse()
    params = sum(p.numel() for p in model.parameters()) / 1e6
    was_training = model.training
    model.eval()
    x = torch.randn(1, 3, size, size, device=device)
    fc = FlopCounterMode(display=False)
    with fc:
        model.predict(x)
    model.train(was_training)
    return dict(params_M=round(params, 3), gmacs=round(fc.get_total_flops() / 2e9, 3))
