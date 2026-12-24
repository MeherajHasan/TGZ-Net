"""Per-image segmentation metrics at full ground-truth resolution.

Conventions (documented in the paper):
- binary prediction = sigmoid(prob) > 0.5 (no per-image min-max normalisation);
- segmentation metrics are aggregated over GT-positive frames only; GT-empty frames (PolypGen) give an
  image-level false-positive rate instead (see engine.trainer.aggregate);
- HD95 = max of the two directed 95th-percentile surface distances, reported as % of the image diagonal;
  a missed polyp (empty prediction on a GT-positive frame) scores 100 %;
- dice_tb = PraNet-toolbox Dice (min-max normalised map, mean over 256 thresholds) for literature comparability;
- precision / recall (sensitivity) / F2 of the binary mask (pixel level, per image);
- S-measure, mean E-measure and weighted F-measure from PySODMetrics (same definitions as the PraNet /
  Polyp-PVT toolbox: probability map scaled to 0-255 and min-max normalised), MAE on the probability map.
"""
import numpy as np
from scipy import ndimage


def dice_iou(pred, gt):
    p, g = pred.astype(bool), gt.astype(bool)
    ps, gs = p.sum(), g.sum()
    if ps == 0 and gs == 0:
        return 1.0, 1.0
    inter = np.logical_and(p, g).sum()
    return 2 * inter / (ps + gs), inter / (ps + gs - inter)


def _surface(m):
    return m & ~ndimage.binary_erosion(m, border_value=0)


def hd95_pct(pred, gt):
    """HD95 as % of the image diagonal (GT-positive frames only; missed polyp = 100)."""
    p, g = pred.astype(bool), gt.astype(bool)
    diag = float(np.hypot(*g.shape))
    if not g.any():
        return float("nan")
    if not p.any():
        return 100.0
    sp, sg = _surface(p), _surface(g)
    dt_g = ndimage.distance_transform_edt(~sg)
    dt_p = ndimage.distance_transform_edt(~sp)
    return 100.0 * float(max(np.percentile(dt_g[sp], 95), np.percentile(dt_p[sg], 95))) / diag


def dice_toolbox(prob, gt):
    """PraNet MATLAB toolbox meanDic: min-max normalise, Dice at thresholds 1:-1/255:0, mean."""
    g = gt.astype(bool)
    rng = prob.max() - prob.min()
    q = (prob - prob.min()) / rng if rng > 0 else np.zeros_like(prob)
    bins = np.clip((q * 255).astype(np.int64), 0, 255)
    hp = np.bincount(bins[g], minlength=256)[::-1].cumsum()   # TP at threshold t = 255..0
    hn = np.bincount(bins[~g], minlength=256)[::-1].cumsum()  # FP
    gs = g.sum()
    d = 2 * hp / (hp + hn + gs + 1e-20)
    return float(d.mean())


def _object(fg, gt):
    x = fg[gt]
    if x.size == 0:
        return 0.0
    mu = x.mean()
    sd = x.std(ddof=1) if x.size > 1 else 0.0
    return 2 * mu / (mu ** 2 + 1 + sd + 1e-20)


def _s_object(pred, gt):
    fg = np.where(gt, pred, 0)
    bg = np.where(~gt, 1 - pred, 0)
    u = gt.mean()
    return u * _object(fg, gt) + (1 - u) * _object(bg, ~gt)


def _centroid(gt):
    h, w = gt.shape
    if gt.sum() == 0:
        return w // 2, h // 2
    ys, xs = np.nonzero(gt)
    return int(round(xs.mean())) + 1, int(round(ys.mean())) + 1


def _ssim(pred, gt):
    gt = gt.astype(np.float64)
    n = pred.size
    x, y = pred.mean(), gt.mean()
    sx = ((pred - x) ** 2).sum() / (n - 1 + 1e-20)
    sy = ((gt - y) ** 2).sum() / (n - 1 + 1e-20)
    sxy = ((pred - x) * (gt - y)).sum() / (n - 1 + 1e-20)
    a = 4 * x * y * sxy
    b = (x ** 2 + y ** 2) * (sx + sy)
    if a != 0:
        return a / (b + 1e-20)
    return 1.0 if b == 0 else 0.0


def _s_region(pred, gt):
    X, Y = _centroid(gt)
    h, w = gt.shape
    area = h * w
    parts = [(slice(0, Y), slice(0, X)), (slice(0, Y), slice(X, w)), (slice(Y, h), slice(0, X)), (slice(Y, h), slice(X, w))]
    s = 0.0
    for r, c in parts:
        g, p = gt[r, c], pred[r, c]
        if g.size == 0:
            continue
        s += g.size / area * _ssim(p, g)
    return s


def s_measure(prob, gt, alpha=0.5):
    gt = gt.astype(bool)
    y = gt.mean()
    if y == 0:
        return 1 - prob.mean()
    if y == 1:
        return prob.mean()
    q = alpha * _s_object(prob, gt) + (1 - alpha) * _s_region(prob, gt)
    return max(q, 0.0)


def sod_metrics(prob, gt):
    import py_sod_metrics as psm

    p8, g8 = (np.clip(prob, 0, 1) * 255).astype(np.uint8), (gt > 0).astype(np.uint8) * 255
    out = {}
    for name, cls, get in (("s_alpha", psm.Smeasure, lambda r: r["sm"]), ("e_mean", psm.Emeasure, lambda r: r["em"]["curve"].mean()),
                           ("wfm", psm.WeightedFmeasure, lambda r: r["wfm"])):
        o = cls()
        o.step(pred=p8, gt=g8)
        out[name] = float(get(o.get_results()))
    return out


def image_metrics(prob, gt):
    """prob: float [0,1] HxW at GT resolution; gt: {0,1} HxW."""
    pred = prob > 0.5
    d, i = dice_iou(pred, gt)
    g = gt.astype(bool)
    tp = float(np.logical_and(pred, g).sum())
    prec = tp / pred.sum() if pred.sum() else float(not g.any())
    rec = tp / g.sum() if g.any() else float("nan")
    f2 = 5 * prec * rec / (4 * prec + rec) if (g.any() and prec + rec > 0) else 0.0
    return dict(dice=float(d), iou=float(i), precision=float(prec), recall=float(rec), f2=float(f2),
                dice_tb=dice_toolbox(prob, gt), mae=float(np.abs(prob - gt).mean()), **sod_metrics(prob, gt),
                hd95_pct=hd95_pct(pred, gt),
                gt_area=float(gt.mean()), gt_empty=bool(gt.sum() == 0), pred_empty=bool(pred.sum() == 0))
