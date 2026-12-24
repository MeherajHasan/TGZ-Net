"""Paradigm-guided foveated magnification (separable saliency warp).

The transformer branch's (detached) probability map p marks where a polyp is. We build a separable,
monotone warp that gives the high-saliency rows/columns more pixels, so the CNN branch sees the polyp
magnified at the SAME input resolution (no extra FLOPs). The CNN output is mapped back with the inverse warp.

Magnification target ("size canonicalisation"): a polyp of predicted area a is enlarged by
M = clamp(sqrt(a_ref / a), 1, m_max) per axis, so small unseen polyps approach the training-size regime
and large polyps (a >= a_ref) are left untouched. a = 0 (nothing detected) -> identity warp.

Extent rule (a_ref=None, final TGZ-Net): M = clamp(fill / w, 1, m_max) per axis, where w is the share of the axis that the
polyp and its margin cover. The polyp is enlarged until it fills this share of the axis, by m_max at most. No area estimate.
"""
import os
import torch
import torch.nn.functional as F


def _blur(p, k):
    return F.avg_pool2d(p, k, stride=1, padding=k // 2, count_include_pad=False) if k > 1 else p


def _inv(G, u):
    """Invert monotone per-row CDFs G (B, N) sampled at x = linspace(0,1,N), at query points u (B, M)."""
    B, N = G.shape
    i = torch.searchsorted(G.contiguous(), u.contiguous()).clamp(1, N - 1)
    g0, g1 = G.gather(1, i - 1), G.gather(1, i)
    t = ((u - g0) / (g1 - g0).clamp_min(1e-8)).clamp(0, 1)
    return ((i - 1).float() + t) / (N - 1)


def _cdf(m, lam):
    g = 1 + lam[:, None] * m                       # density: polyp rows/cols get (1 + lam) weight
    c = torch.cumsum(g, 1)
    return (c - c[:, :1]) / (c[:, -1:] - c[:, :1]).clamp_min(1e-8)


def _odd(v, H, ref=384):
    """Pixel window defined at the 384 reference, scaled to the current size (kept odd)."""
    v = int(round(v * H / ref))
    return v + 1 - v % 2 if v > 1 else 1


def fovea_grids(p, a_ref=0.08, m_max=2.0, k=17, thr=0.5, thr_lo=0.0, dil=1, m_min=1.0, extras=False, fill=0.80):
    """p: (B,1,H,W) prob in [0,1]. Returns (warp_grid, unwarp_grid), each (B,H,W,2) for grid_sample(align_corners=True).
    k / dil are given at 384 px and scaled to H. M < m_min -> exact identity (no zoom).
    extras=True also returns M (B,) and the area Jacobian J (B,1,H,W) of the zoom in original coordinates."""
    p = p.float()
    B, _, H, W = p.shape
    k, dil = _odd(k, H), _odd(dil, H)
    sp = F.max_pool2d(p, dil, stride=1, padding=dil // 2) if dil > 1 else p   # dil: zoom the polyp AND a margin
    s = _blur(sp, k)[:, 0]                         # uniformly, so the magnification change sits in background, not on the edge
    mx, my = s.amax(1), s.amax(2)                  # (B,W), (B,H) marginal saliency
    area = (p[:, 0] > thr).float().mean((1, 2))
    if thr_lo > 0:  # soft fallback: nothing above thr but a weak peak above thr_lo -> canonicalise that region
        lo = (area == 0) & (p.amax((1, 2, 3)) > thr_lo)
        area = torch.where(lo, (p[:, 0] > thr_lo).float().mean((1, 2)), area)
    if a_ref is None:                              # extent rule: only the per-axis limit fill / w below reduces m_max
        M = torch.where(area > 0, torch.full_like(area, m_max), torch.ones_like(area))
    else:
        M = torch.where(area > 0, (a_ref / area.clamp_min(1e-6)).sqrt(), torch.ones_like(area)).clamp(1, m_max)
    M = torch.where(M < m_min, torch.ones_like(M), M)

    def lam_for(m):                                # solve (1+lam)/(1+lam*w) = M for lam, w = salient fraction
        w = (m > 0.5).float().mean(1).clamp(1e-3, 0.999)
        mc = torch.minimum(M, (fill / w).clamp_min(1.0))   # axis cap: the background keeps 1 - fill of the axis
        return ((mc - 1) / (1 - mc * w).clamp_min(1 - fill)).clamp(0, 16 if fill <= 0.80 else 64)

    nz = lambda m: m / m.amax(1, keepdim=True).clamp_min(1e-6)   # peak-normalised (tiny/weak polyps lose peak to the blur)
    mx, my = nz(mx), nz(my)                        # identity is still guaranteed by M = 1 when area = 0
    Gx, Gy = _cdf(mx, lam_for(mx)), _cdf(my, lam_for(my))
    ux, uy = torch.linspace(0, 1, W, device=p.device).expand(B, W), torch.linspace(0, 1, H, device=p.device).expand(B, H)
    Xi, Yi = _inv(Gx, ux) * 2 - 1, _inv(Gy, uy) * 2 - 1           # warp: output pixel -> input coordinate
    Xf, Yf = Gx * 2 - 1, Gy * 2 - 1                               # unwarp: original pixel -> warped coordinate
    ident = (M <= 1.0)[:, None]                                    # exact identity (no fp jitter) when not zooming;
    Xi, Yi = torch.where(ident, ux * 2 - 1, Xi), torch.where(ident, uy * 2 - 1, Yi)   # no host sync (CUDA-graph safe)
    Xf, Yf = torch.where(ident, ux * 2 - 1, Xf), torch.where(ident, uy * 2 - 1, Yf)
    mk = lambda X, Y: torch.stack((X[:, None, :].expand(B, H, W), Y[:, :, None].expand(B, H, W)), -1)
    if not extras:
        return mk(Xi, Yi), mk(Xf, Yf)
    jx = torch.gradient((Xf + 1) / 2, dim=1)[0] * (W - 1)        # output px per input px, per axis
    jy = torch.gradient((Yf + 1) / 2, dim=1)[0] * (H - 1)
    J = (jy[:, :, None] * jx[:, None, :])[:, None]
    return mk(Xi, Yi), mk(Xf, Yf), M, J


def warp(x, grid, mode="bilinear"):
    return F.grid_sample(x.float(), grid, mode=mode, padding_mode="border", align_corners=True).to(x.dtype)


def fuse_logit(pa, pb, wb=None):
    """Fuse two branch probabilities into one logit. FUSE=poe (final model): product of experts, the sum of the branch
    logits (wb: optional per-pixel weight of branch b, weights renormalised to sum 2). Default: logit of the mean
    probability (the earlier rule, kept for the logged runs)."""
    if os.environ.get("FUSE") == "poe":
        lg = lambda q: torch.log(q.float().clamp(1e-6, 1 - 1e-6)) - torch.log1p(-q.float().clamp(1e-6, 1 - 1e-6))
        return lg(pa) + lg(pb) if wb is None else 2 * (lg(pa) + wb * lg(pb)) / (wb + 1)
    p = (pa + pb) / 2 if wb is None else (pa + wb * pb) / (wb + 1)
    p = p.clamp(1e-6, 1 - 1e-6)
    return torch.log(p) - torch.log1p(-p)


def fuse_tag():
    """Suffix for output directories of the ablation scripts: '' for the earlier mean rule, '_poe' for the final rule."""
    return "_poe" if os.environ.get("FUSE") == "poe" else ""


def guide_errors(z, p=0.5):
    """Training only: turn a nearly perfect guide (logits, B x 1 x H x W) into the kinds of wrong guide seen on unseen frames.
    Each frame is changed with probability p: missed polyp, displaced, too large or too small, only a part found, or an extra region."""
    B, _, H, W = z.shape
    z, out = z.float(), []
    for i in range(B):
        t = z[i:i + 1]
        if torch.rand(()) < p:
            k = int(torch.randint(0, 5, ())); r = torch.rand(4).tolist()
            if k == 0:                                               # polyp missed: no zoom
                t = torch.full_like(t, -20.0)
            elif k == 1:                                             # displaced by up to 20% of the frame
                A = torch.tensor([[[1, 0, .8 * (r[0] - .5)], [0, 1, .8 * (r[1] - .5)]]], device=t.device, dtype=t.dtype)
                t = F.grid_sample(t + 20, F.affine_grid(A, t.shape, align_corners=False), align_corners=False) - 20
            elif k == 2:                                             # region grown or eroded
                n = 2 * int(1 + r[0] * W * 0.08) + 1
                t = F.max_pool2d(t, n, 1, n // 2) if r[1] < 0.5 else -F.max_pool2d(-t, n, 1, n // 2)
            else:
                h, w = int(H * (.05 + .25 * r[0])), int(W * (.05 + .25 * r[1]))
                a, b, t = int(r[2] * (H - h)), int(r[3] * (W - w)), t.clone()
                if k == 3:                                           # extra region anywhere in the frame
                    t[..., a:a + h, b:b + w] = 5.0
                else:                                                # one side of the polyp is not found
                    m = (t[0, 0] > 0).nonzero()
                    if len(m):
                        cy, cx = m.float().mean(0).long().tolist()
                        if r[0] < .5:
                            t[..., :cy, :] = -20.0
                        else:
                            t[..., :, :cx] = -20.0
        out.append(t)
    return torch.cat(out)
