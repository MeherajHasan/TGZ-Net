"""Candidate architectural blocks screened on the PVT-x43 + EMCAD-decoder base (plug_emcad_b2_x43_*).

stk  scale-tied multi-dilation depthwise mixing (one shared 3x3 kernel at dilations 1,2,3, per-branch BN+act)
amp  amplitude-anchored skips: low-frequency Fourier amplitude of shallow skips blended toward a source EMA
hr   1/2-resolution refinement head fed by a light image stem (small polyps)
unc  uncertainty-guided decoder refinement at 1/4 (second look restricted to uncertain pixels, decoder only)
"""
import types

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaleTiedMSDC(nn.Module):
    """Drop-in for EMCAD's MSDC: returns a list of branch outputs (summed by MSCB)."""

    def __init__(self, c, stride=1, act=nn.ReLU, dils=(1, 2, 3)):
        super().__init__()
        self.stride, self.dils = stride, dils
        self.w = nn.Parameter(torch.empty(c, 1, 3, 3))
        nn.init.kaiming_normal_(self.w, mode="fan_out")
        self.pw = nn.Sequential(nn.Conv2d(c, c, 1, stride, groups=c, bias=False), nn.BatchNorm2d(c), act(inplace=True))
        self.bn = nn.ModuleList([nn.BatchNorm2d(c) for _ in dils])
        self.act = act(inplace=True)
        self.c = c

    def forward(self, x):
        outs = [self.pw(x)]
        for d, bn in zip(self.dils, self.bn):
            outs.append(self.act(bn(F.conv2d(x, self.w, None, self.stride, d, d, self.c))))
        return outs


def patch_scale_tied(decoder):
    from importlib import import_module  # noqa: F401
    n = 0
    for name, mod in list(decoder.named_modules()):
        if type(mod).__name__ == "MSCB":
            act = nn.ReLU6 if getattr(mod, "activation", "relu") == "relu6" else nn.ReLU
            mod.msdc = ScaleTiedMSDC(mod.ex_channels, mod.stride, act)
            mod.n_scales = 4
            n += 1
    return n


class AmpAnchor(nn.Module):
    """Fourier amplitude anchoring of a skip feature: |F| inside a low-frequency box is blended toward an EMA of the
    training amplitude (per channel), phase kept; the blend weight is a learned per-channel gate (init ~0.12)."""

    def __init__(self, c, hw, r=0.25, mom=0.01):
        super().__init__()
        self.r, self.mom = r, mom
        self.g = nn.Parameter(torch.full((c,), -2.0))
        self.register_buffer("amp", torch.zeros(c, hw[0], hw[1] // 2 + 1))
        self.register_buffer("seen", torch.zeros(()))

    def forward(self, x):
        xf = x.float()
        X = torch.fft.rfft2(xf, norm="ortho")
        A, P = X.abs(), torch.angle(X)
        h, w = A.shape[-2:]
        if self.training:
            with torch.no_grad():
                m = A.mean(0)
                if m.shape == self.amp.shape:
                    if self.seen.item() == 0:
                        self.amp.copy_(m)
                        self.seen.fill_(1)
                    else:
                        self.amp.lerp_(m, self.mom)
        src = self.amp if self.amp.shape == A.shape[1:] else F.interpolate(self.amp[None], size=(h, w), mode="bilinear",
                                                                           align_corners=False)[0]
        fy = torch.fft.fftfreq(2 * (h // 2) if h % 2 == 0 else h, device=x.device)[:h].abs()
        fx = torch.fft.rfftfreq(2 * (w - 1), device=x.device)[:w]
        mask = ((fy[:, None] <= self.r / 2) & (fx[None, :] <= self.r / 2)).float()
        lam = torch.sigmoid(self.g).view(1, -1, 1, 1) * mask
        A2 = A * (1 - lam) + src[None] * lam
        y = torch.fft.irfft2(torch.polar(A2, P), s=xf.shape[-2:], norm="ortho")
        return y.to(x.dtype)


class HRRefine(nn.Module):
    """1/2-resolution refinement: image stem (stride 2) + upsampled 1/4 decoder feature -> logit at 1/2."""

    def __init__(self, cd, cs=24):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, cs, 3, 2, 1, bias=False), nn.BatchNorm2d(cs), nn.ReLU(inplace=True),
                                  nn.Conv2d(cs, cs, 3, 1, 1, groups=cs, bias=False), nn.BatchNorm2d(cs), nn.ReLU(inplace=True))
        self.red = nn.Sequential(nn.Conv2d(cd, cs, 1, bias=False), nn.BatchNorm2d(cs))
        self.mix = nn.Sequential(nn.Conv2d(cs + 1, cs, 3, 1, 1, bias=False), nn.BatchNorm2d(cs), nn.ReLU(inplace=True),
                                 nn.Conv2d(cs, cs, 3, 1, 1, groups=cs, bias=False), nn.BatchNorm2d(cs), nn.ReLU(inplace=True))
        self.head = nn.Conv2d(cs, 1, 1)

    def forward(self, img, d1, p1_low):
        s = self.stem(img)
        u = F.interpolate(self.red(d1), size=s.shape[-2:], mode="bilinear", align_corners=False)
        pl = F.interpolate(p1_low, size=s.shape[-2:], mode="bilinear", align_corners=False)
        return pl + self.head(self.mix(torch.cat([s + u, pl], 1)))  # residual on the 1/4 logit


class UncRefine(nn.Module):
    """Second look on uncertain pixels: d1 + f(d1 * u), u = 1 - |2p - 1| from the first 1/4 logit."""

    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(c + 1, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                               nn.Conv2d(c, c, 5, 1, 2, groups=c, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                               nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c))
        nn.init.zeros_(self.f[-1].weight)

    def forward(self, d1, p1):
        u = 1 - (2 * torch.sigmoid(p1.float()) - 1).abs()
        return d1 + self.f(torch.cat([d1 * u.to(d1.dtype), u.to(d1.dtype)], 1))


class LocalContrastSkip(nn.Module):
    """Multi-radius local-contrast skip: z_r = (x - mean_r(x)) / std_r(x) over box windows of radius r, mixed by a
    zero-initialised 1x1 conv and added to the skip. Cancels spatially varying gain/offset (endoscope light fall-off)."""

    def __init__(self, c, radii):
        super().__init__()
        self.radii = radii
        self.mix = nn.Sequential(nn.Conv2d(c * len(radii), c, 1, groups=c, bias=False), nn.BatchNorm2d(c))
        nn.init.zeros_(self.mix[1].weight)

    def forward(self, x):
        xf = x.float()
        zs = []
        for r in self.radii:
            k = 2 * r + 1
            mu = F.avg_pool2d(xf, k, 1, r, count_include_pad=False)
            var = (F.avg_pool2d(xf * xf, k, 1, r, count_include_pad=False) - mu * mu).clamp_min(1e-5)
            zs.append((xf - mu) / var.sqrt())
        z = torch.stack(zs, 2).flatten(1, 2)  # (B, C*R, H, W), channel-major so groups=c mixes radii per channel
        return x + self.mix(z.to(x.dtype))


class IllumField(nn.Module):
    """Learned illumination normaliser at the input: a tiny net predicts a smooth log-gain field on an 8x8 grid
    (bilinear up) from a downsampled image; the image is divided by the gain (Retinex-style). Zero-init = identity."""

    def __init__(self, g=8):
        super().__init__()
        self.g = g
        self.net = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(16, 16, 3, 1, 1),
                                 nn.ReLU(inplace=True), nn.Conv2d(16, 3, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        lg = self.net(F.adaptive_avg_pool2d(x, 4 * self.g))
        lg = F.interpolate(F.adaptive_avg_pool2d(lg, self.g), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return x * torch.exp(-lg)


_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _smooth(x, f=16):
    """Cheap wide low-pass: area-downsample by f, bilinear back."""
    h, w = x.shape[-2:]
    return F.interpolate(F.adaptive_avg_pool2d(x, (max(h // f, 1), max(w // f, 1))), size=(h, w), mode="bilinear",
                         align_corners=False)


class PhotoStem(nn.Module):
    """Shortcut-breaking photometric stem (no parameters). Kvasir polyps are far brighter and more specular than their
    surroundings (V 0.81 vs 0.56, 30% specular) while unseen-centre false positives sit on bright folds / glare.
    rtx: divide out the local illumination field (Retinex reflectance, luminance smoothed at 1/f of the frame), so only
         relative, local shading remains; spc: replace specular pixels (high V, low S) by a normalised-convolution fill."""

    def __init__(self, rtx=True, spc=True, f=16, v_thr=0.9, s_thr=0.25):
        super().__init__()
        self.rtx, self.spc, self.f, self.v_thr, self.s_thr = rtx, spc, f, v_thr, s_thr

    def forward(self, x):
        mean, std = _MEAN.to(x.device, torch.float32), _STD.to(x.device, torch.float32)
        img = (x.float() * std + mean).clamp(0, 1)
        if self.spc:
            v = img.amax(1, keepdim=True)
            s = 1 - img.amin(1, keepdim=True) / v.clamp_min(1e-3)
            m = ((v > self.v_thr) & (s < self.s_thr)).float()
            m = F.max_pool2d(m, 5, 1, 2)
            keep = 1 - m
            fill = None
            for f in (8, 32, 10 ** 6):  # normalised convolution, coarser where the local support is too small
                num = _smooth(img * keep, f) if f < 10 ** 6 else (img * keep).sum((2, 3), keepdim=True).expand_as(img)
                den = _smooth(keep, f) if f < 10 ** 6 else keep.sum((2, 3), keepdim=True).expand_as(keep)
                ok = (den > 0.3).float() if f < 10 ** 6 else torch.ones_like(den)
                est = num / den.clamp_min(1e-3)
                fill = est if fill is None else fill
                fill = torch.where((ok > 0) & (fill_ok < 0.5) if f != 8 else ok > 0, est, fill) if f != 8 else est
                fill_ok = ok if f == 8 else torch.maximum(fill_ok, ok)
            img = img * keep + fill.clamp(0, 1) * m
        if self.rtx:
            lum = img.amax(1, keepdim=True)
            ill = _smooth(lum, self.f).clamp_min(0.05)
            img = (img / ill * ill.mean((2, 3), keepdim=True)).clamp(0, 1)
        return ((img - mean) / std).to(x.dtype)


class LumaDecorrSkip(nn.Module):
    """Luminance-decorrelated skip gating (no learned gate). For each image and skip channel, the spatial Pearson
    correlation rho_c between the channel and the local luminance (input max-RGB, area-resized to the skip grid) is
    measured; the channel is scaled by (1 - |rho_c|^gamma). Channels that merely track brightness / glare (the Kvasir
    shortcut) are attenuated in proportion; shape/texture channels pass. Fixed so training cannot re-open the shortcut."""

    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, f, lum):
        l = F.adaptive_avg_pool2d(lum, f.shape[-2:]).float()
        ff = f.float()
        fc = ff - ff.mean((2, 3), keepdim=True)
        lc = l - l.mean((2, 3), keepdim=True)
        rho = (fc * lc).mean((2, 3)) / (fc.pow(2).mean((2, 3)).sqrt() * lc.pow(2).mean((2, 3)).sqrt() + 1e-5)
        g = 1 - rho.abs().clamp(0, 1).pow(self.gamma)
        self._g = g.detach()
        return (ff * g[..., None, None]).to(f.dtype)


class SlotNeck(nn.Module):
    """Slot-competitive, mucosa-referenced neck (SCN) at 1/16. K background slots (mucosa / glare / fold / border modes)
    and M lesion slots compete for every token (softmax over slots, slot attention); the per-pixel lesion
    responsibility r_L is supervised with the mask (so lesion slots mean lesion), and each token is re-expressed
    relative to the frame's own reconstructed background (t - b) before re-entering the decoder skip."""

    def __init__(self, c, d=128, k_bg=4, m_les=2, iters=2):
        super().__init__()
        self.k, self.m, self.iters, self.d = k_bg, m_les, iters, d
        self.inp = nn.Sequential(nn.Conv2d(c, d, 1, bias=False), nn.BatchNorm2d(d))
        self.norm_t = nn.LayerNorm(d)
        self.slots = nn.Parameter(torch.randn(k_bg + m_les, d) * d ** -0.5)
        self.q, self.kk, self.v = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.norm_s = nn.LayerNorm(d)
        self.gru = nn.GRUCell(d, d)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.ReLU(inplace=True), nn.Linear(2 * d, d))
        self.out = nn.Sequential(nn.Conv2d(d + 1, c, 1, bias=False), nn.BatchNorm2d(c))
        nn.init.zeros_(self.out[1].weight)

    def forward(self, x):
        B, _, H, W = x.shape
        t = self.inp(x).float().flatten(2).transpose(1, 2)  # (B, N, d)
        t = self.norm_t(t)
        k, v = self.kk(t), self.v(t)
        s = self.slots.float()[None].repeat(B, 1, 1)
        for _ in range(self.iters):
            q = self.q(self.norm_s(s))
            att = torch.softmax(torch.einsum("bnd,bsd->bns", k, q) * self.d ** -0.5, dim=-1)  # compete over slots
            w = att / att.sum(1, keepdim=True).clamp_min(1e-6)
            upd = torch.einsum("bns,bnd->bsd", w, v)
            s = self.gru(upd.reshape(-1, self.d), s.reshape(-1, self.d)).view(B, -1, self.d)
            s = s + self.mlp(s)
        r_les = att[..., self.k:].sum(-1)  # (B, N) lesion responsibility
        bg = torch.einsum("bns,bsd->bnd", att[..., :self.k], s[:, :self.k]) / att[..., :self.k].sum(-1, keepdim=True).clamp_min(1e-6)
        rel = (t - bg).transpose(1, 2).reshape(B, self.d, H, W)
        r = r_les.view(B, 1, H, W)
        y = x + self.out(torch.cat([rel, r], 1).to(x.dtype))
        logit = torch.log(r.clamp(1e-4, 1 - 1e-4) / (1 - r).clamp(1e-4, 1))
        return y, logit


def haar_detail(x):
    """Orthonormal Haar DWT, detail sub-bands only (LH, HL, HH) at half resolution."""
    a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    return torch.cat([(a + b - c - d) / 2, (a - b + c - d) / 2, (a - b - c + d) / 2], 1)


class WaveletDetailSkip(nn.Module):
    """Carries the Haar detail bands of the finer encoder stage into the next coarser skip (zero-init 1x1 mix), so
    edges / texture of small, dim polyps that strided patch merging smooths away reach the coarse skips."""

    def __init__(self, c_fine, c_coarse):
        super().__init__()
        self.mix = nn.Sequential(nn.Conv2d(3 * c_fine, c_coarse, 1, bias=False), nn.BatchNorm2d(c_coarse))
        nn.init.zeros_(self.mix[1].weight)

    def forward(self, fine, coarse):
        return coarse + self.mix(haar_detail(fine))


class StridePreservingContext(nn.Module):
    """1/16 bottleneck: multi-dilation depthwise context (rates 1,2,4,8) with residual, replacing the 1/32 stage."""

    def __init__(self, c, rates=(1, 2, 4, 8)):
        super().__init__()
        self.br = nn.ModuleList([nn.Sequential(nn.Conv2d(c, c, 3, padding=r, dilation=r, groups=c, bias=False),
                                               nn.BatchNorm2d(c), nn.GELU()) for r in rates])
        self.fuse = nn.Sequential(nn.Conv2d(c * len(rates), c, 1, bias=False), nn.BatchNorm2d(c))
        nn.init.zeros_(self.fuse[1].weight)

    def forward(self, x):
        return x + self.fuse(torch.cat([b(x) for b in self.br], 1))


class DisagreementGatedFusion(nn.Module):
    """Fuses a convolutional companion branch into the PVT skip at one scale. Both features are projected to a shared
    space; an agreement gate sigma(W[p*q, |p-q|]) selects what enters the PVT stream (zero-init residual, so training
    starts from the PVT model), and the channel-mean branch disagreement D attenuates the fused feature where the two
    inductive biases disagree: y = (f_p + Z(g * (p + q))) * sigmoid(b - softplus(w) * D), b init 4 (gate ~ 1)."""

    def __init__(self, c_p, c_c, d=None):
        super().__init__()
        d = d or c_p
        self.pp = nn.Sequential(nn.Conv2d(c_p, d, 1, bias=False), nn.BatchNorm2d(d))
        self.pc = nn.Sequential(nn.Conv2d(c_c, d, 1, bias=False), nn.BatchNorm2d(d))
        self.gate = nn.Conv2d(2 * d, d, 1)
        self.z = nn.Sequential(nn.Conv2d(d, c_p, 1, bias=False), nn.BatchNorm2d(c_p))
        nn.init.zeros_(self.z[1].weight)
        self.b = nn.Parameter(torch.tensor(4.0))
        self.w = nn.Parameter(torch.tensor(0.0))

    def forward(self, fp, fc):
        if fc.shape[-2:] != fp.shape[-2:]:
            fc = F.interpolate(fc, size=fp.shape[-2:], mode="bilinear", align_corners=False)
        p, q = self.pp(fp), self.pc(fc)
        g = torch.sigmoid(self.gate(torch.cat([p * q, (p - q).abs()], 1)))
        y = fp + self.z(g * (p + q))
        dis = (F.normalize(p.float(), dim=1) - F.normalize(q.float(), dim=1)).pow(2).sum(1, keepdim=True)  # in [0, 4]
        self._dis = dis.detach()
        return y * torch.sigmoid(self.b - F.softplus(self.w) * dis).to(y.dtype)


class InstanceQueryHead(nn.Module):
    """Instance-query decoder on top of the EMCAD pyramid. Q learnable queries read the 1/16 and 1/8 decoder features
    (cross-attention), interact (self-attention), and each emits a mask (dot product with a 1/4 pixel embedding) and an
    objectness score. Training: Hungarian matching of queries to GT connected components; unmatched queries are pushed
    to 'no polyp'. Output: noisy-OR of score-weighted masks, so a candidate blob survives only if its own query rates it
    as a polyp (instance-level selection instead of independent pixel decisions)."""

    def __init__(self, chs=(320, 128, 64), d=128, q=8, layers=3, heads=4):
        super().__init__()
        self.q, self.layers = q, layers
        self.mem = nn.ModuleList([nn.Conv2d(c, d, 1) for c in chs[:2]])
        self.lvl = nn.Parameter(torch.zeros(2, d))
        self.pix = nn.Sequential(nn.Conv2d(chs[2], d, 3, padding=1), nn.GELU(), nn.Conv2d(d, d, 1))
        self.query = nn.Parameter(torch.randn(q, d) * 0.02)
        self.qpos = nn.Parameter(torch.randn(q, d) * 0.02)
        self.ca = nn.ModuleList([nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(layers)])
        self.sa = nn.ModuleList([nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(layers)])
        self.ff = nn.ModuleList([nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)) for _ in range(layers)])
        self.n = nn.ModuleList([nn.ModuleList([nn.LayerNorm(d) for _ in range(3)]) for _ in range(layers)])
        self.mask_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.score = nn.Linear(d, 1)

    @staticmethod
    def _pos(h, w, d, device):
        y, x = torch.meshgrid(torch.linspace(0, 1, h, device=device), torch.linspace(0, 1, w, device=device), indexing="ij")
        f = torch.arange(d // 4, device=device).float()
        f = 1.0 / (100 ** (f / (d // 4)))
        e = [torch.sin(x[..., None] * f * 6.283), torch.cos(x[..., None] * f * 6.283),
             torch.sin(y[..., None] * f * 6.283), torch.cos(y[..., None] * f * 6.283)]
        return torch.cat(e, -1).flatten(0, 1)  # (h*w, d)

    def forward(self, f16, f8, f4):
        with torch.autocast("cuda", enabled=False):  # fp32: bf16 attention/einsum produced NaNs in the matching cost
            return self._forward(f16.float(), f8.float(), f4.float())

    def _forward(self, f16, f8, f4):
        B = f16.shape[0]
        mem, pos = [], []
        for i, f in enumerate((f16, f8)):
            m = self.mem[i](f.float())
            h, w = m.shape[-2:]
            mem.append(m.flatten(2).transpose(1, 2))
            pos.append(self._pos(h, w, m.shape[1], m.device)[None] + self.lvl[i])
        mem, pos = torch.cat(mem, 1), torch.cat(pos, 1)
        k = mem + pos
        t = self.query[None].repeat(B, 1, 1)
        qp = self.qpos[None]
        for l in range(self.layers):
            n0, n1, n2 = self.n[l]
            t = n0(t + self.ca[l](t + qp, k, mem, need_weights=False)[0])
            tq = t + qp
            t = n1(t + self.sa[l](tq, tq, t, need_weights=False)[0])
            t = n2(t + self.ff[l](t))
        pe = self.pix(f4.float())
        masks = torch.einsum("bqd,bdhw->bqhw", self.mask_mlp(t), pe)  # (B, Q, H/4, W/4) logits
        scores = self.score(t)[..., 0]  # (B, Q) logits
        prob = torch.sigmoid(scores)[..., None, None] * torch.sigmoid(masks)
        comp = 1 - torch.exp(torch.log1p(-prob.clamp(max=1 - 1e-5)).sum(1, keepdim=True))  # noisy-OR
        comp = comp.clamp(1e-5, 1 - 1e-5)
        return torch.log(comp) - torch.log1p(-comp), masks, scores

    @staticmethod
    def loss(masks, scores, y, neg_w=0.1):
        import cv2
        import numpy as np
        from scipy.optimize import linear_sum_assignment
        h, w = masks.shape[-2:]
        yq = (F.adaptive_max_pool2d(y, (h, w)) > 0.5)[:, 0]
        ynp = yq.cpu().numpy().astype(np.uint8)
        pm = torch.sigmoid(masks.float())
        tgt_s = torch.zeros_like(scores, dtype=torch.float32)
        ml, nm = masks.new_zeros(()).float(), 0
        for b in range(masks.shape[0]):
            n, lab = cv2.connectedComponents(ynp[b])
            if n <= 1:
                continue
            gts = torch.from_numpy(np.stack([lab == j for j in range(1, n)])).to(masks.device).float()  # (K, h, w)
            inter = torch.einsum("qhw,khw->qk", pm[b], gts)
            dice = 1 - (2 * inter + 1) / (pm[b].sum((1, 2))[:, None] + gts.sum((1, 2))[None] + 1)
            cost = torch.nan_to_num(dice - torch.sigmoid(scores[b].float())[:, None], nan=1e3, posinf=1e3, neginf=-1e3)
            qi, ki = linear_sum_assignment(cost.detach().cpu().numpy())
            for a, c in zip(qi, ki):
                tgt_s[b, a] = 1
                lg, g = masks[b, a].float(), gts[c]
                ml = ml + F.binary_cross_entropy_with_logits(lg, g) + dice[a, c]
                nm += 1
        wts = torch.where(tgt_s > 0, torch.ones_like(tgt_s), torch.full_like(tgt_s, neg_w))
        sl = F.binary_cross_entropy_with_logits(scores.float(), tgt_s, weight=wts, reduction="sum") / wts.sum()
        return ml / max(nm, 1) + sl


class LightFPNHead(nn.Module):
    """Companion's own light decoder (top-down FPN, 1/16 -> 1/4) so the companion is a full segmenter on its own."""

    def __init__(self, chs, d=64):
        super().__init__()
        self.lat = nn.ModuleList([nn.Sequential(nn.Conv2d(c, d, 1, bias=False), nn.BatchNorm2d(d)) for c in chs])
        self.smooth = nn.Sequential(nn.Conv2d(d, d, 3, padding=1, bias=False), nn.BatchNorm2d(d), nn.ReLU(inplace=True))
        self.out = nn.Conv2d(d, 1, 1)

    def forward(self, c1, c2, c3):
        t = self.lat[2](c3)
        t = self.lat[1](c2) + F.interpolate(t, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        t = self.lat[0](c1) + F.interpolate(t, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        return self.out(self.smooth(t))


def install(net, tok):
    """Patch an EMCADNet instance in place according to tokens; returns a description string."""
    desc = []
    if "stk" in tok:
        desc.append(f"stk x{patch_scale_tied(net.decoder)}")
    ch = [512, 320, 128, 64]
    if "iq" in tok:
        net.iq = InstanceQueryHead((ch[1], ch[2], ch[3]))
        desc.append("iq")
    COMP = {"hyb": "convnext_nano.in12k_ft_in1k", "hybn": "convnext_nano.in12k_ft_in1k", "hybp": "convnext_pico.d1_in1k",
            "hybf": "convnext_femto.d1_in1k", "hybd": "convnext_nano.in12k_ft_in1k", "hybdp": "convnext_pico.d1_in1k"}
    hk = next((t for t in tok if t in COMP), None)
    if hk is not None:  # convolutional companion encoder (ConvNeXt stages 1-3) + disagreement-gated fusion
        import timm
        net.cnn = timm.create_model(COMP[hk], pretrained=True, features_only=True, out_indices=(0, 1, 2))
        for st in (net.cnn.stages_0, net.cnn.stages_1, net.cnn.stages_2):  # activation checkpointing (fits bs16 in 12 GB)
            st.grad_checkpointing = True
        from torch.utils.checkpoint import checkpoint
        for blocks in (net.backbone.block1, net.backbone.block2, net.backbone.block3):  # PVT blocks: LayerNorm only, exact
            for blk in blocks:
                blk.forward = (lambda x, H, W, f=blk.forward, b=blk:
                               checkpoint(f, x, H, W, use_reentrant=False) if b.training else f(x, H, W))
        cc = net.cnn.feature_info.channels()
        net.fuse = nn.ModuleList([DisagreementGatedFusion(ch[3], cc[0]), DisagreementGatedFusion(ch[2], cc[1]),
                                  DisagreementGatedFusion(ch[1], cc[2])])
        if "hybn" in tok:  # ablation: naive fusion (no agreement / disagreement gating)
            for f in net.fuse:
                f.forward = (lambda fp, fc, f=f: fp + f.z(f.pp(fp) + f.pc(fc)))
        net.cnn_head = nn.Conv2d(cc[2], 1, 1)  # branch head on the companion (keeps it a segmenter on its own)
        if hk in ("hybd", "hybdp"):  # decoupled: own light decoder + full loss, stop-gradient into the fusion, output averaging
            net.cnn_dec = LightFPNHead(cc)
            net._decoupled = True
            net._nc = 0.5 if "nc" in tok else 0.0  # negative-correlation ('be different') weight on the two branches' errors
        desc.append("hyb")
    if "s16" in tok:  # keep the bottleneck at 1/16: stage-4 embedding stride 1, decoder's first upsample removed
        pe = net.backbone.patch_embed4.proj
        pe.stride = (1, 1)
        net.decoder.eucb3.up_dwc[0].scale_factor = 1
        net.s16 = StridePreservingContext(ch[0])
        desc.append("s16")
    if "dwt" in tok:
        net.dwt = nn.ModuleList([WaveletDetailSkip(ch[3], ch[2]), WaveletDetailSkip(ch[2], ch[1])])
        desc.append("dwt")
    if "amp" in tok:
        net.amp = nn.ModuleList([AmpAnchor(ch[3], (88, 88)), AmpAnchor(ch[2], (44, 44))])  # 1/4 and 1/8 skips
        desc.append("amp")
    if "hr" in tok or "hr2" in tok:
        net.hr = HRRefine(ch[3])
        desc.append("hr")
    if "unc" in tok:
        net.unc = UncRefine(ch[3])
        desc.append("unc")
    if "lcn" in tok:
        net.lcn = nn.ModuleList([LocalContrastSkip(ch[3], (5, 11)), LocalContrastSkip(ch[2], (3, 7))])
        desc.append("lcn")
    if {"rtx", "spc"} & set(tok):
        net.photo = PhotoStem(rtx="rtx" in tok, spc="spc" in tok)
        desc.append("photo")
        if "dual" in tok:  # dual-view stem: the photometrically normalised view enters through a twin patch embedding
            pe = net.backbone.patch_embed1.proj
            net.proj_n = nn.Conv2d(pe.in_channels, pe.out_channels, pe.kernel_size, pe.stride, pe.padding)
            with torch.no_grad():
                net.proj_n.weight.copy_(pe.weight * 0.5)
                net.proj_n.bias.copy_(pe.bias * 0.5)
            net._dual = True

            def _hook(_m, _i, out, net=net):
                return out * 0.5 + net.proj_n(net._xn) if getattr(net, "_xn", None) is not None else out
            pe.register_forward_hook(_hook)
            desc.append("dual")
    if "scn" in tok:
        net.scn = SlotNeck(ch[1])
        desc.append("scn")
    if "lds" in tok:
        net.lds = LumaDecorrSkip()
        desc.append("lds")
    if "illum" in tok:
        net.illum = IllumField()
        desc.append("illum")
    if desc:
        net.forward = types.MethodType(_forward, net)
    return ",".join(desc)


def _forward(self, x, mode="test"):
    if hasattr(self, "lds"):  # luminance of the raw input (before any stem), max-RGB in [0, 1]
        lum = (x.float() * _STD.to(x.device) + _MEAN.to(x.device)).clamp(0, 1).amax(1, keepdim=True)
    if hasattr(self, "photo"):
        if getattr(self, "_dual", False):
            self._xn = self.photo(x)  # consumed by the twin patch embedding hook; x stays the original view
        else:
            x = self.photo(x)
    if hasattr(self, "illum"):
        x = self.illum(x)
    x1, x2, x3, x4 = self.backbone(x)
    aux = []
    comp = None
    if hasattr(self, "cnn"):
        c1, c2, c3 = self.cnn(x)
        if getattr(self, "_decoupled", False):
            comp = self.cnn_dec(c1, c2, c3)  # companion's own prediction (1/4)
            c1, c2, c3 = c1.detach(), c2.detach(), c3.detach()  # the fusion reads but never trains the companion
        x1, x2, x3 = self.fuse[0](x1, c1), self.fuse[1](x2, c2), self.fuse[2](x3, c3)
        aux.append(F.interpolate(self.cnn_head(c3) if comp is None else comp, size=x.shape[-2:], mode="bilinear"))
    if hasattr(self, "s16"):
        x4 = self.s16(x4)
    if hasattr(self, "dwt"):
        x2 = self.dwt[0](x1, x2)
        x3 = self.dwt[1](x2, x3)
    if hasattr(self, "lcn"):
        x1, x2 = self.lcn[0](x1), self.lcn[1](x2)
    if hasattr(self, "lds"):
        x1, x2 = self.lds(x1, lum), self.lds(x2, lum)
    if hasattr(self, "amp"):
        x1, x2 = self.amp[0](x1), self.amp[1](x2)
    if hasattr(self, "scn"):
        x3, l3 = self.scn(x3)
        aux.append(F.interpolate(l3, scale_factor=16, mode="bilinear"))
    d = self.decoder(x4, [x3, x2, x1])
    p4, p3, p2 = self.out_head4(d[0]), self.out_head3(d[1]), self.out_head2(d[2])
    d1 = d[3]
    p1 = self.out_head1(d1)
    hw = x.shape[-2:]
    outs = aux + [F.interpolate(p4, size=hw, mode="bilinear"), F.interpolate(p3, size=hw, mode="bilinear"),
            F.interpolate(p2, size=hw, mode="bilinear")]
    if hasattr(self, "unc"):
        outs.append(F.interpolate(p1, scale_factor=4, mode="bilinear"))
        d1 = self.unc(d1, p1)
        p1 = self.out_head1(d1)
    if hasattr(self, "hr"):
        outs.append(F.interpolate(p1, scale_factor=4, mode="bilinear"))
        p0 = self.hr(x, d1, p1)
        outs.append(F.interpolate(p0, scale_factor=2, mode="bilinear"))
    else:
        outs.append(F.interpolate(p1, scale_factor=4, mode="bilinear"))
    if comp is not None:
        main = outs[-1]
        cf = aux[-1]
        if self.training:
            self._div = (main, cf) if self._nc > 0 else None
        else:  # inference: average the two branches' probabilities (one network, one pass)
            pm = (torch.sigmoid(main.float()) + torch.sigmoid(cf.float())) / 2
            pm = pm.clamp(1e-5, 1 - 1e-5)
            outs.append(torch.log(pm) - torch.log1p(-pm))
    if hasattr(self, "iq"):
        lg, masks, scores = self.iq(d[1], d[2], d[3])
        self._iq = (masks, scores) if self.training else None
        outs.append(F.interpolate(lg, size=x.shape[-2:], mode="bilinear"))
    return outs
