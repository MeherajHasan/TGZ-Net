"""Unified training / evaluation loop shared by all baselines and CertiPolyp."""
import csv
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..data.dataset import PolypDataset, eval_collate
from ..losses.structure import edge_from_mask, structure_loss
from ..metrics.seg_metrics import image_metrics

SCALES = (256, 352, 448)  # multi-scale training {0.75, 1, 1.25} x 352, rounded to multiples of 32



def compute_loss(model, outs, y):
    loss = 0.0
    for i, o in enumerate(outs):
        if i == getattr(model, "edge_index", None):
            e = edge_from_mask(F.interpolate(y, size=o.shape[-2:], mode="nearest"))
            loss = loss + F.binary_cross_entropy_with_logits(o, e)
        else:
            loss = loss + structure_loss(o, y)
    return loss


def train_one_epoch(model, loader, opt, sched, scaler_dtype, clip=0.5, accum=1):
    model.train()
    tot, n = 0.0, 0
    opt.zero_grad(set_to_none=True)
    for it, (x, y) in enumerate(loader):
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        s = SCALES[np.random.randint(len(SCALES))]
        if s != x.shape[-1]:
            x = F.interpolate(x, size=(s, s), mode="bilinear", align_corners=False)
            y = (F.interpolate(y, size=(s, s), mode="bilinear", align_corners=False) > 0.5).float()
        with torch.autocast("cuda", dtype=scaler_dtype):
            if hasattr(model, "training_step"):  # models that own their loss (e.g. region verification)
                loss = model.training_step(x, y)
            else:
                outs = model(x)
        if not hasattr(model, "training_step"):
            loss = compute_loss(model, [o.float() for o in outs], y)
        (loss / accum).backward()
        if (it + 1) % accum == 0:  # gradient accumulation keeps the effective batch fixed for memory-heavy models
            if clip:
                for grp in (model.branch_params() if hasattr(model, "branch_params") else [model.parameters()]):
                    torch.nn.utils.clip_grad_norm_(grp, clip)  # per-branch clipping keeps decoupled branches independent
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        tot += loss.item() * x.size(0)
        n += x.size(0)
    return tot / max(n, 1)


def _metric_job(args):
    prob, gt, name = args
    r = image_metrics(prob.astype(np.float32), gt)
    r["name"] = name
    return r


@torch.no_grad()
def evaluate(model, pairs, root, size=352, bs=8, workers=6, dtype=torch.bfloat16, per_image_csv=None, cpu_jobs=12):
    """GPU inference; per-image metrics at full GT resolution computed in a CPU process pool (bounded queue)."""
    import multiprocessing as mp
    from collections import deque

    model.eval()
    ds = PolypDataset(pairs, root, size=size, train=False)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers, collate_fn=eval_collate)
    rows, pending = [], deque()
    with mp.get_context("fork").Pool(cpu_jobs) as pool:
        for x, _, fulls, names in dl:
            with torch.autocast("cuda", dtype=dtype):
                logit = model.predict(x.cuda(non_blocking=True)).float()
            for j in range(x.size(0)):
                gt = fulls[j].numpy()
                prob = torch.sigmoid(F.interpolate(logit[j:j + 1], size=gt.shape, mode="bilinear", align_corners=False))
                pending.append(pool.apply_async(_metric_job, ((prob[0, 0].cpu().numpy().astype(np.float16), gt, names[j]),)))
            while len(pending) > 4 * cpu_jobs:
                rows.append(pending.popleft().get())
        rows += [p.get() for p in pending]
    if per_image_csv:
        os.makedirs(os.path.dirname(per_image_csv), exist_ok=True)
        with open(per_image_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return aggregate(rows)


@torch.no_grad()
def curve_eval(model, pairs, root, size=352, bs=16, dtype=torch.bfloat16):
    """Learning-curve point (CURVES=1): structure loss, Dice and IoU at network resolution, no augmentation, eval mode.
    Used on the val split and on a fixed train subset so train and val are measured the same way."""
    model.eval()
    dl = DataLoader(PolypDataset(pairs, root, size=size, train=False), batch_size=bs, shuffle=False, num_workers=4,
                    collate_fn=eval_collate, generator=torch.Generator().manual_seed(0))
    L, D, I, n = 0.0, 0.0, 0.0, 0
    for x, y, _, _ in dl:
        y = y.cuda().float()
        y = y if y.dim() == 4 else y[:, None]
        with torch.autocast("cuda", dtype=dtype):
            z = model.predict(x.cuda(non_blocking=True)).float()
        z = F.interpolate(z, size=y.shape[-2:], mode="bilinear", align_corners=False)
        L += float(structure_loss(z, y)) * x.size(0)
        p, g = (z > 0).float(), (y > 0.5).float()
        inter, ps, gs = (p * g).sum((1, 2, 3)), p.sum((1, 2, 3)), g.sum((1, 2, 3))
        pos = gs > 0
        D += float(((2 * inter + 1e-6) / (ps + gs + 1e-6))[pos].sum()); I += float(((inter + 1e-6) / (ps + gs - inter + 1e-6))[pos].sum())
        n += int(pos.sum())
    model.train()
    return dict(loss=round(L / len(dl.dataset), 4), dice=round(D / max(n, 1), 4), iou=round(I / max(n, 1), 4))


def aggregate(rows):
    """Segmentation metrics over GT-positive frames; image-level FP rate over GT-empty frames."""
    pos = [r for r in rows if not r["gt_empty"]]
    neg = [r for r in rows if r["gt_empty"]]
    agg = {k: float(np.mean([r[k] for r in pos])) for k in ("dice", "iou", "precision", "recall", "f2", "dice_tb", "mae", "s_alpha", "e_mean", "wfm", "hd95_pct")}
    agg["missed_polyp_frames"] = int(sum(r["pred_empty"] for r in pos))
    agg["n_pos"], agg["n_empty"] = len(pos), len(neg)
    agg["empty_fp_rate"] = float(np.mean([not r["pred_empty"] for r in neg])) if neg else float("nan")
    return agg


def _worker_init(_):
    """albumentations keeps its own RNG: reseed it per worker from torch's per-worker seed (seed-reproducible)."""
    info = torch.utils.data.get_worker_info()
    info.dataset.aug.set_random_seed(info.seed % 2 ** 32)
    np.random.seed(info.seed % 2 ** 32)


def fit(model, train_pairs, val_pairs, root, out_dir, epochs=100, bs=16, lr=1e-4, wd=1e-4, warmup=1,
        size=352, workers=8, dtype=torch.bfloat16, seed=0, accum=1, log=print, neg_p=0.0):
    """AdamW + linear warm-up + cosine decay. Model selection: best val mDice if a val split exists, else last epoch."""
    ds = PolypDataset(train_pairs, root, size=size, train=True, neg_p=neg_p, zo=getattr(model, "zo", 0.0),
                     zo_ver=getattr(model, "zo_ver", 1), strong_aug=getattr(model, "sa", False),
                     zo_add=getattr(model, "zo_add", 0.0))
    dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=workers, drop_last=True, pin_memory=True,
                    persistent_workers=True, worker_init_fn=_worker_init,
                    generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    total, warm = epochs * (len(dl) // accum), warmup * (len(dl) // accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    best, best_ep, hist = -1.0, -1, []
    os.makedirs(out_dir, exist_ok=True)
    swa, swa_n, swa_start = None, 0, epochs // 2 + 1  # uniform weight average over the 2nd half (if model.swa)
    for ep in range(1, epochs + 1):
        t = time.time()
        loss = train_one_epoch(model, dl, opt, sched, dtype, accum=accum)
        rec = dict(epoch=ep, loss=round(loss, 4), sec=round(time.time() - t, 1))
        if getattr(model, "rvh", False):
            st = model.rvh_stats
            rec.update(rvh_pos=st["n_pos"], rvh_neg=st["n_neg"], rvh_tpr=round(st["tp"] / max(st["n_pos"], 1), 3),
                       rvh_tnr=round(st["tn"] / max(st["n_neg"], 1), 3))
            model.rvh_stats = dict(n_pos=0, n_neg=0, tp=0, tn=0)
        if getattr(model, "pr", False):
            st = model.pr_stats
            rec.update(pr_pos=st["pos"], pr_neg=st["neg"], pr_tpr=round(st["tp"] / max(st["pos"], 1), 3),
                       pr_tnr=round(st["tn"] / max(st["neg"], 1), 3))
            model.pr_stats = dict(n=0, pos=0, neg=0, tp=0, tn=0)
        if getattr(model, "ct", False):
            st, n = model.ct_stats, max(model.ct_stats["n"], 1)
            rec.update(ct_thr=round(st["thr"] / n, 3), ct_fnr_t=round(st["fnr_t"] / n, 4), ct_cov=round(st["cov"] / n, 4),
                       ct_eff=round(st["eff"] / n, 4))
            model.ct_stats = dict(n=0, thr=0.0, fnr_t=0.0, cov=0.0, eff=0.0)
        if getattr(model, "rce", False):
            st, n = model.rce_stats, max(model.rce_stats["n"], 1)
            rec.update(rce_inv=round(st["inv"] / n, 4), rce_risk=round(st["risk"] / n, 4),
                       rce_tgt=round(st["tgt_mean"] / n, 4))
            model.rce_stats = dict(n=0, inv=0.0, risk=0.0, tgt_mean=0.0)
        if getattr(model, "dx", False):
            st, n = model.dx_stats, max(model.dx_stats["n"], 1)
            rec.update(dx_img_fp=st["img_with_fp"], dx_fp_frac=round(st["fp_frac"] / n, 5),
                       dx_on_fp=round(st["dx_on_fp"] / n, 3), dx_on_gt=round(st["dx_on_gt"] / n, 3))
            model.dx_stats = dict(n=0, img_with_fp=0, fp_frac=0.0, dx_on_fp=0.0, dx_on_gt=0.0)
        if getattr(model, "sc", False):
            st, n = model.sc_stats, max(model.sc_stats["n"], 1)
            rec.update(sc_abs_err=round(st["err"] / n, 3))
            model.sc_stats = dict(n=0, err=0.0)
        if getattr(model, "el", False):
            st, n = model.el_stats, max(model.el_stats["n"], 1)
            rec.update(el_fp=st["fp_branch"], el_gt=st["gt_branch"], el_multi=st.get("multi", 0), el_l2=round(st["l2"] / n, 4))
            model.el_stats = dict(n=0, fp_branch=0, gt_branch=0, l2=0.0)
        if os.environ.get("CURVES") and val_pairs:
            sub = train_pairs[:: max(1, len(train_pairs) // 160)]  # fixed 160-frame train subset
            for nm, pp in (("tr", sub), ("val", val_pairs)):
                c = curve_eval(model, pp, root, size=size)
                rec.update({f"{nm}_{k}": v for k, v in c.items()})
        if val_pairs and (ep % 2 == 0 or ep > epochs - 20):
            v = evaluate(model, val_pairs, root, size=size)
            rec["val_dice_full" if os.environ.get("CURVES") else "val_dice"] = round(v["dice"], 4)  # keep curve keys clean
            if v["dice"] > best:
                best, best_ep = v["dice"], ep
                torch.save(model.state_dict(), os.path.join(out_dir, "best.pth"))
        if getattr(model, "swa", False) and ep >= swa_start:
            sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
            if swa is None:
                swa = sd
            else:
                for k, v in sd.items():
                    if v.is_floating_point():
                        swa[k].mul_(swa_n / (swa_n + 1)).add_(v / (swa_n + 1))
                    else:
                        swa[k] = v
            swa_n += 1
        hist.append(rec)
        log(rec)
    torch.save(model.state_dict(), os.path.join(out_dir, "last.pth"))
    ckpt = "best.pth" if val_pairs else "last.pth"
    if swa is not None:  # the averaged weights are the selected model (no checkpoint picking on the val split)
        ref = model.state_dict()
        torch.save({k: v.to(ref[k].dtype) for k, v in swa.items()}, os.path.join(out_dir, "swa.pth"))
        ckpt = "swa.pth"
        model.load_state_dict(torch.load(os.path.join(out_dir, ckpt), map_location="cuda"))
        if val_pairs:
            best = evaluate(model, val_pairs, root, size=size)["dice"]
            log(dict(swa_epochs=swa_n, swa_val_dice=round(best, 4)))
    model.load_state_dict(torch.load(os.path.join(out_dir, ckpt), map_location="cuda"))
    return dict(selected=ckpt, best_val_dice=best, best_epoch=best_ep, history=hist)
