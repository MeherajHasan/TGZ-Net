"""Segment-then-verify polyp segmenter (early design, not part of TGZ-Net; its signed-distance target is still used).

PVT-v2 encoder -> light top-down decoder of re-parameterisable depthwise blocks -> mask logits (1/4, 1/8, 1/16)
-> optional Region Verification Head (RVH): every connected component of the predicted mask is scored from
features pooled inside the component and in a context ring around it, plus shape cues; rejected components are
suppressed at inference.
-> optional Risk-Curve Embedding (RCE): a compact embedding z of the deepest encoder features, trained to predict the
image's own segmentation-risk curve (risk sufficiency) while staying invariant to feature-statistics (style)
perturbation of the encoder (shift minimality). Weighted conformal risk control estimates its density ratios in z,
not in the raw feature space, which keeps the weights bounded on unseen centres.
"""
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..losses.structure import structure_loss
from .pvtv2 import pvt_v2_b0, pvt_v2_b1, pvt_v2_b2

ENC = {"b0": (pvt_v2_b0, [32, 64, 160, 256], 32), "b1": (pvt_v2_b1, [64, 128, 320, 512], 48),
       "b2": (pvt_v2_b2, [64, 128, 320, 512], 64)}


def conv_bn(cin, cout, k=1, groups=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, groups=groups, bias=False), nn.BatchNorm2d(cout))


def _fuse_conv_bn(conv, bn):
    std = (bn.running_var + bn.eps).sqrt()
    w = conv.weight * (bn.weight / std).reshape(-1, 1, 1, 1)
    b = bn.bias - bn.running_mean * bn.weight / std
    return w, b


class RepDW(nn.Module):
    """Depthwise mixer with parallel DW5x5 / DW3x3 / DW1x1 / identity-BN branches during training, merged into one
    DW5x5 conv for inference (structural re-parameterisation), then GELU + pointwise conv; residual.
    e > 1: inverted residual (pointwise expansion to e*c + GELU before the depthwise mixer, projection back to c)."""

    def __init__(self, c, e=1, st=False):
        super().__init__()
        ce = c * e
        self.c = ce
        # st (scale-tied): the 3x3 branch kernel is re-applied at dilations 2 and 3 with its own BN per scale, so one
        # learned local pattern is detected at three lesion scales; all branches fold into a single DW7x7 at inference.
        self.st = st
        self.k = 7 if st else 5
        if st:
            self.bd = nn.ModuleList([nn.BatchNorm2d(ce), nn.BatchNorm2d(ce)])
        self.pin = nn.Sequential(conv_bn(c, ce, 1), nn.GELU()) if e > 1 else nn.Identity()
        self.b5, self.b3, self.b1 = conv_bn(ce, ce, 5, ce), conv_bn(ce, ce, 3, ce), conv_bn(ce, ce, 1, ce)
        self.bid = nn.BatchNorm2d(ce)
        self.fused = None
        self.pw = conv_bn(ce, c, 1)
        self.act = nn.GELU()

    def forward(self, x):
        h = self.pin(x)
        if self.fused is not None:
            y = self.fused(h)
        else:
            y = self.b5(h) + self.b3(h) + self.b1(h) + self.bid(h)
            if self.st:
                k3 = self.b3[0].weight
                for d, bn in zip((2, 3), self.bd):
                    y = y + bn(F.conv2d(h, k3, None, padding=d, dilation=d, groups=self.c))
        return x + self.pw(self.act(y))

    @torch.no_grad()
    def fuse(self):
        w5, b5 = _fuse_conv_bn(self.b5[0], self.b5[1])
        w3, b3 = _fuse_conv_bn(self.b3[0], self.b3[1])
        w1, b1 = _fuse_conv_bn(self.b1[0], self.b1[1])
        std = (self.bid.running_var + self.bid.eps).sqrt()
        wid = torch.zeros_like(w5)
        wid[:, 0, 2, 2] = self.bid.weight / std
        bid = self.bid.bias - self.bid.running_mean * self.bid.weight / std
        w = w5 + F.pad(w3, [1, 1, 1, 1]) + F.pad(w1, [2, 2, 2, 2]) + wid
        b = b5 + b3 + b1 + bid
        if self.st:
            w = F.pad(w, [1, 1, 1, 1])
            k3 = self.b3[0].weight
            for d, bn in zip((2, 3), self.bd):
                sd = (bn.running_var + bn.eps).sqrt()
                kd = torch.zeros(self.c, 1, 2 * d + 1, 2 * d + 1, device=w.device, dtype=w.dtype)
                kd[:, :, ::d, ::d] = k3 * (bn.weight / sd).reshape(-1, 1, 1, 1)
                p = 3 - d
                w = w + F.pad(kd, [p, p, p, p])
                b = b + bn.bias - bn.running_mean * bn.weight / sd
            del self.bd
        conv = nn.Conv2d(self.c, self.c, self.k, padding=self.k // 2, groups=self.c, bias=True).to(w.device)
        conv.weight.copy_(w)
        conv.bias.copy_(b)
        self.fused = conv
        del self.b5, self.b3, self.b1, self.bid


class RegionVerifier(nn.Module):
    """Scores candidate regions from (inside, context ring, contrast) pooled features + shape cues."""

    def __init__(self, c, ring=5, hidden=64):
        super().__init__()
        self.ring = ring
        self.mlp = nn.Sequential(nn.Linear(3 * c + 4, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, feat, masks, prob):
        """feat (C,H,W); masks (K,H,W) float {0,1}; prob (H,W) -> scores (K,) logits."""
        K = masks.shape[0]
        ringm = F.max_pool2d(masks[:, None], 2 * self.ring + 1, 1, self.ring)[:, 0] - masks
        f = feat.flatten(1)  # C,HW
        a_in = masks.flatten(1).sum(1).clamp_min(1.0)
        a_rg = ringm.flatten(1).sum(1).clamp_min(1.0)
        e_in = masks.flatten(1) @ f.t() / a_in[:, None]
        e_rg = ringm.flatten(1) @ f.t() / a_rg[:, None]
        p = prob.flatten()[None]
        mp = (masks.flatten(1) * p).sum(1) / a_in
        xp = (masks.flatten(1) * p).amax(1)
        area = torch.log(a_in / masks[0].numel())
        rp = (ringm.flatten(1) * p).sum(1) / a_rg
        shape = torch.stack([area, mp, xp, rp], 1)
        return self.mlp(torch.cat([e_in, e_rg, e_in - e_rg, shape], 1)).squeeze(1)


def components(binary, max_k=8, min_px=2):
    """binary (H,W) uint8 numpy -> list of (H,W) bool masks, largest first."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    order = np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1
    return [lab == k for k in order[:max_k] if stats[k, cv2.CC_STAT_AREA] >= min_px]


class StylePerturb(nn.Module):
    """Training-only feature-statistics perturbation (SWPA in the handoff; DSU-style, Li et al. ICLR 2022): channel
    mean/std of each instance are resampled from a Gaussian whose spread is the batch variance of those statistics.
    Removes centre-specific photometric statistics from low-level features; identity at inference (zero cost)."""

    def __init__(self, p=0.5, eps=1e-6):
        super().__init__()
        self.p, self.eps = p, eps

    def forward(self, x, force=False, shared=False):
        """shared=True: ONE random style offset for the whole batch (a synthetic 'hospital'), not one per image."""
        if not force and (not self.training or torch.rand(1).item() > self.p):
            return x
        if x.size(0) < 2:
            return x
        xf = x.float()
        mu = xf.mean((2, 3), keepdim=True)
        sig = (xf.var((2, 3), keepdim=True) + self.eps).sqrt()
        s_mu = (mu.var(0, keepdim=True) + self.eps).sqrt()
        s_sig = (sig.var(0, keepdim=True) + self.eps).sqrt()
        rnd = (lambda t: torch.randn_like(t[:1]).expand_as(t)) if shared else torch.randn_like
        if getattr(self, "pair", False) and not shared:  # mirror-twin: x and flip(x) (batch halves) share one style draw
            rnd = lambda t: torch.randn_like(t[: t.size(0) // 2]).repeat(2, 1, 1, 1)
        mu2 = mu + rnd(mu) * s_mu
        sig2 = (sig + rnd(sig) * s_sig).clamp(min=self.eps)
        return (((xf - mu) / sig) * sig2 + mu2).to(x.dtype)


class ChanAtt(nn.Module):
    """Channel attention (CBAM / EMCAD-CAB style), used for the decoder-attention diagnostic."""

    def __init__(self, c, r=16):
        super().__init__()
        h = max(c // r, 4)
        self.mlp = nn.Sequential(nn.Conv2d(c, h, 1, bias=False), nn.ReLU(inplace=True), nn.Conv2d(h, c, 1, bias=False))

    def forward(self, x):
        return x * torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1)))


class SpAtt(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        return x * torch.sigmoid(self.conv(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))


class GateSkip(nn.Module):
    """Attention-gated skip (Attention U-Net / EMCAD-LGAG style): the decoder signal g gates the skip x."""

    def __init__(self, c, groups=None):
        super().__init__()
        gr = groups or c // 2
        self.wg = nn.Sequential(nn.Conv2d(c, c // 2, 3, padding=1, groups=gr, bias=False), nn.BatchNorm2d(c // 2))
        self.wx = nn.Sequential(nn.Conv2d(c, c // 2, 3, padding=1, groups=gr, bias=False), nn.BatchNorm2d(c // 2))
        self.psi = nn.Sequential(nn.Conv2d(c // 2, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        return x * self.psi(F.relu(self.wg(g) + self.wx(x)))


class StyleReanchor(nn.Module):
    """Shift-adaptive style re-anchoring (SAR). Keeps EMA statistics of the per-image channel style (mean, std) seen in
    training. At any input, each channel's style shift z (in units of the training spread) sets a learned gate
    g = sigmoid(a - softplus(b) z): in-distribution channels pass unchanged, out-of-distribution channels are blended
    toward the source style. One pass, 2C params per stage, no extra cost at inference beyond channel statistics."""

    def __init__(self, c, mom=0.01, eps=1e-5):
        super().__init__()
        self.mom, self.eps = mom, eps
        for n, v in (("mu_m", 0.0), ("mu_s", 1.0), ("sg_m", 1.0), ("sg_s", 1.0)):
            self.register_buffer(n, torch.full((c,), v))
        self.register_buffer("init", torch.zeros(()))
        self.a = nn.Parameter(torch.full((c,), 3.0))
        self.b = nn.Parameter(torch.full((c,), 0.5413))  # softplus(0.5413) = 1

    def forward(self, x):
        xf = x.float()
        mu = xf.mean((2, 3))
        sg = (xf.var((2, 3)) + self.eps).sqrt()
        if self.training and x.size(0) > 1:
            with torch.no_grad():
                st = (mu.mean(0), mu.std(0) + self.eps, sg.mean(0), sg.std(0) + self.eps)
                if self.init.item() == 0:
                    for buf, v in zip((self.mu_m, self.mu_s, self.sg_m, self.sg_s), st):
                        buf.copy_(v)
                    self.init.fill_(1)
                else:
                    for buf, v in zip((self.mu_m, self.mu_s, self.sg_m, self.sg_s), st):
                        buf.lerp_(v, self.mom)
        z = 0.5 * ((mu - self.mu_m).abs() / self.mu_s + (sg - self.sg_m).abs() / self.sg_s)
        g = torch.sigmoid(self.a - F.softplus(self.b) * z)[..., None, None]
        re = (xf - mu[..., None, None]) / sg[..., None, None] * self.sg_m.view(1, -1, 1, 1) + self.mu_m.view(1, -1, 1, 1)
        self._g = g.detach()
        return (g * xf + (1 - g) * re).to(x.dtype)


class RiskEmbed(nn.Module):
    """z = LN(MLP(GAP(f4))) in R^d (no affine, so the invariance loss cannot shrink the scale) and a linear read-out
    of the risk curve (K logits)."""

    def __init__(self, c4, d=16, k=5, hidden=64):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(c4, hidden), nn.GELU(), nn.Linear(hidden, d), nn.LayerNorm(d, elementwise_affine=False))
        self.risk = nn.Linear(d, k)

    def forward(self, f4):
        z = self.embed(f4.float().mean((2, 3)))
        return z, self.risk(z)


def risk_curve(prob, y, thr=(0.5, 0.3, 0.15, 0.05)):
    """Per-image risk targets and validity mask: FNR at each threshold (defined when the GT has a polyp) and
    FDR at 0.5 (defined when something is predicted). prob, y: (B,H,W) float / bool."""
    yf = y.float().flatten(1)
    npos = yf.sum(1)
    t, m = [], []
    for th in thr:
        pred = (prob > th).float().flatten(1)
        t.append(1 - (pred * yf).sum(1) / npos.clamp(min=1)); m.append(npos > 0)
    pred = (prob > 0.5).float().flatten(1)
    npred = pred.sum(1)
    t.append((pred * (1 - yf)).sum(1) / npred.clamp(min=1)); m.append(npred > 0)
    return torch.stack(t, 1), torch.stack(m, 1).float()


_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
_STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)


def hospital_photometric(x):
    """One shared random photometric 'device' transform for a whole batch (input is ImageNet-normalised):
    per-channel gain (white balance), gamma, contrast, brightness, optional blur."""
    m, sd = _MEAN.to(x.device, x.dtype), _STD.to(x.device, x.dtype)
    im = (x * sd + m).clamp(0, 1)
    gain = torch.empty(1, 3, 1, 1, device=x.device).uniform_(0.8, 1.2)
    gamma = float(torch.empty(1).uniform_(0.7, 1.4))
    con, bri = float(torch.empty(1).uniform_(0.75, 1.25)), float(torch.empty(1).uniform_(-0.1, 0.1))
    im = (im * gain).clamp(0, 1) ** gamma
    im = ((im - im.mean((1, 2, 3), keepdim=True)) * con + im.mean((1, 2, 3), keepdim=True) + bri).clamp(0, 1)
    if torch.rand(1).item() < 0.5:
        k = int(torch.randint(1, 3, (1,))) * 2 + 1
        im = F.avg_pool2d(F.pad(im, [k // 2] * 4, mode="replicate"), k, stride=1)
    return ((im - m) / sd).to(x.dtype)


def sdf_target(mask_np, clip=0.2):
    """Normalised signed distance (positive inside), clipped to +-clip of the image side, scaled to [-1, 1]."""
    H, W = mask_np.shape
    if mask_np.max() == 0:
        return np.full((H, W), -1.0, np.float32)
    din = cv2.distanceTransform(mask_np, cv2.DIST_L2, 3)
    dout = cv2.distanceTransform(1 - mask_np, cv2.DIST_L2, 3)
    d = (din - dout) / (clip * max(H, W))
    return np.clip(d, -1, 1).astype(np.float32)


class SegVerify(nn.Module):
    """Flags (parsed from the registry name segv_<enc>[_rvh][_sw][_sdf][_rce]):
    rvh = Region Verification Head; sw = training-time style perturbation inside the encoder, after stages 1-2
    (deeper stages see the perturbed statistics, as in DSU); rce = Risk-Curve Embedding for weighted CRC;
    sdf = auxiliary signed-distance head (training only, dropped at inference)."""

    def __init__(self, enc="b0", rvh=False, sw=False, sdf=False, rce=False, nw=False, e=1, ep=False, ct=False, pr=False, weights_dir=None, rvh_weight=0.5,
                 dx=False, dx_weight=1.0, el=False, el_weight=0.5, sc=False, sc_weight=0.2, t1=False, st=False, h4=False, ip=False, x4=0, ns=False, mh=0, mh2=False, mt=0, sar=0, at=False, lg=False,
                 sdf_weight=0.5, tau=0.0, rce_dim=16, risk_weight=0.5, inv_weight=1.0, alpha=0.1, ct_weight=1.0,
                 ct_kappa=5.0, ct_temp=0.5):
        super().__init__()
        self.enc_name = enc
        if enc.startswith("dv2"):  # DINOv2 ViT-S/14 (reg4) foundation encoder; multi-depth tokens resampled to a 4-level pyramid
            import timm
            self.backbone = timm.create_model("vit_small_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True)
            dims, c = [384] * 4, 64
            self.dino_in = 448 if enc.endswith("h") else 336
        else:
            cls, dims, c = ENC[enc]
            self.backbone = cls()
            if weights_dir:
                sd = torch.load(os.path.join(weights_dir, f"pvt_v2_{enc}.pth"), map_location="cpu")
                missing, unexpected = self.backbone.load_state_dict(sd, strict=False)
                assert not missing, missing
        if x4:  # capacity re-balancing: drop the last (pretrained) 1/32 transformer block (~3.2M params on B2)
            for _ in range(int(x4)):
                del self.backbone.block4[-1]
        # nw: native-width decoder (each level keeps the encoder width: narrow at 1/4, wide at 1/32, as in EMCAD);
        # otherwise one shared width c. Top-down features are projected at the LOW resolution, then upsampled
        # (bilinear upsampling commutes with a 1x1 conv, so this is exact and cheaper).
        ws = list(dims) if nw else [c] * 4
        self.ws = ws
        self.lat = nn.ModuleList([conv_bn(d, w) for d, w in zip(dims, ws)])
        self.proj = nn.ModuleList([conv_bn(ws[i + 1], ws[i]) if ws[i + 1] != ws[i] else nn.Identity() for i in range(3)])
        # ip (in-image prototypes): the 1/16 coarse mask pools image-specific polyp / background prototypes from d3;
        # finer levels are re-scored by their cosine similarity to these prototypes (both come from the test image).
        self.ip = ip
        self.ns = ns  # style-free skips: instance-normalise the shallow (1/4, 1/8) encoder features before the decoder
        self.mt = int(mt)  # mirror-twin stem: stages 1..mt run on (x, flip x); fused by reflection averaging (exactly flip-equivariant up to stage mt)
        self.mt_pair = False  # set by registry token "mtp"
        self.at = nn.ModuleList([nn.Sequential(ChanAtt(w), SpAtt()) for w in ws]) if at else None
        self.lg = nn.ModuleList([GateSkip(w) for w in ws[:3]]) if lg else None
        self.sar = nn.ModuleList([StyleReanchor(d) for d in dims[:int(sar)]]) if sar else None  # shift-adaptive style re-anchoring after stages 1..sar
        if ip:
            self.ip_k = nn.ModuleList([nn.Conv2d(ws[i], 32, 1) for i in range(2)])
            self.ip_v = nn.ModuleList([nn.Conv2d(ws[2], 32, 1) for _ in range(2)])
            self.ip_out = nn.ModuleList([nn.Conv2d(2, ws[i], 1) for i in range(2)])
            for m in self.ip_out:
                nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        # t1: the 1/4-resolution level (most of the decoder's MACs) uses e=1
        self.blocks = nn.ModuleList([nn.Sequential(RepDW(w, 1 if (t1 and i == 0) else e, st), RepDW(w, 1 if (t1 and i == 0) else e, st))
                                     for i, w in enumerate(ws)])
        self.heads = nn.ModuleList([nn.Conv2d(ws[i], 1, 1) for i in range(4 if h4 else 3)])  # 1/4, 1/8, 1/16 (+1/32 if h4)
        # mh (multi-hypothesis decoding): the 1/4 head emits K candidate masks trained winner-takes-all; a scorer reads
        # each candidate's pooled inside / outside decoder features and predicts its Dice; inference keeps the best one.
        self.mh = int(mh)
        if self.mh:
            self.heads[0] = nn.Conv2d(ws[0], self.mh, 1)
            self.mh2 = mh2  # richer scorer: + 1/16 semantics, uncertainty, agreement with the other candidates; + ranking loss
            nin = 2 * ws[0] + 2 + ((2 * ws[2] + 2) if mh2 else 0)
            self.mh_score = nn.Sequential(nn.Linear(nin, 64 if mh2 else 32), nn.GELU(), nn.Linear(64 if mh2 else 32, 1))
        c = ws[0]
        self.rvh, self.sw, self.sdf, self.rce = rvh, sw, sdf, rce
        self.pr = pr  # image-level polyp-presence head on [GAP, GMP] of f4 (alarm for blind spots, gate for empty frames)
        if pr:
            self.presence = nn.Sequential(nn.Linear(2 * dims[3], 64), nn.GELU(), nn.Linear(64, 1))
            self.pr_stats = dict(n=0, pos=0, neg=0, tp=0, tn=0)
        self.anchor_stats = None  # {stage: (mu, sigma)} source style anchor; set by scripts (test-time) or training
        self.ep, self.ct = ep or ct, ct  # ep: shift episodes (augmentation only); ct: + conformal-training loss
        self.alpha, self.ct_weight, self.ct_kappa, self.ct_temp = alpha, ct_weight, ct_kappa, ct_temp
        self.ct_grid = torch.linspace(0.95, 0.01, 48)
        self.ct_stats = dict(n=0, thr=0.0, fnr_t=0.0, cov=0.0, eff=0.0)
        if sw or rce or ep or ct:
            self.style = StylePerturb()
        if sdf:
            self.sdf_head = nn.Conv2d(c, 1, 1)
        if rce:
            self.riskemb = RiskEmbed(dims[3], d=rce_dim)
            self.risk_weight, self.inv_weight = risk_weight, inv_weight
            self.rce_stats = dict(n=0, inv=0.0, risk=0.0, tgt_mean=0.0)
        if rvh:
            self.ctx = conv_bn(dims[3], c)
            self.verifier = RegionVerifier(2 * c)
        self.dx, self.dx_weight = dx, dx_weight
        if dx:
            # distractor head: a third, competing class for polyp-like regions that are NOT polyps. Its targets are
            # the network's OWN false regions, mined online from the (style-perturbed) training forward pass.
            self.dx_ctx = conv_bn(dims[3], c)
            self.dx_head = nn.Sequential(conv_bn(2 * c, c), nn.ReLU(inplace=True), nn.Conv2d(c, 1, 1))
            nn.init.constant_(self.dx_head[-1].bias, -4.0)
            self.dx_stats = dict(n=0, img_with_fp=0, fp_frac=0.0, dx_on_fp=0.0, dx_on_gt=0.0)
        self.sc, self.sc_weight = sc, sc_weight
        if sc:
            # Scale-Conditioned Decoder: a lesion-scale estimate (log10 of the lesion's share of the frame, regressed
            # from the deepest features) re-tunes every decoder block by FiLM, so the decoder adapts its filters to
            # the lesion scale of each frame (the main cross-centre shift). Zero-initialised = identity at start.
            self.sc_head = nn.Sequential(nn.Linear(2 * dims[3], 16), nn.GELU(), nn.Linear(16, 1))
            self.sc_freq = nn.Parameter(torch.linspace(0.5, 4.0, 8), requires_grad=False)
            self.sc_emb = nn.Sequential(nn.Linear(16, 32), nn.GELU())
            self.sc_film = nn.ModuleList([nn.Linear(32, 2 * w) for w in ws for _ in range(2)])
            for f in self.sc_film:
                nn.init.zeros_(f.weight); nn.init.zeros_(f.bias)
            self.sc_stats = dict(n=0, err=0.0)
        self.el, self.el_weight = el, el_weight
        if el:
            # Explain-away second look: a learned token that erases a region from the stage-1 token grid, so the
            # encoder re-reads the frame as if that region were absent (inhibition of return inside the network)
            self.el_token = nn.Parameter(torch.zeros(dims[0]))
            nn.init.trunc_normal_(self.el_token, std=0.02)
            self.el_stats = dict(n=0, fp_branch=0, gt_branch=0, l2=0.0)
        self.rvh_weight, self.sdf_weight, self.tau = rvh_weight, sdf_weight, tau  # tau: verifier logit threshold
        self.cand_thresholds = (0.5, 0.3, 0.15)
        self.rvh_stats = dict(n_pos=0, n_neg=0, tp=0, tn=0)  # per-epoch verifier diagnostics, reset by the trainer

    def _encode(self, x, perturb=False, force=False, shared=False, tok_mask=None):
        """PVT-v2 forward with optional style perturbation after stages 1 and 2 (so stages 2-4 see it).
        tok_mask (B,1,H/4,W/4 bool): stage-1 tokens replaced by the learned erase token (second look)."""
        if self.enc_name.startswith("dv2"):
            return self._encode_dino(x)
        bb, B, outs = self.backbone, x.shape[0], []
        if self.mt:
            x = torch.cat([x, x.flip(3)])
        for i in range(1, 5):
            x, H, W = getattr(bb, f"patch_embed{i}")(x)
            if i == 1 and tok_mask is not None:
                m = tok_mask.flatten(1)[..., None]  # (B, N, 1)
                x = torch.where(m, self.el_token.to(x.dtype).view(1, 1, -1), x)
            for blk in getattr(bb, f"block{i}"):
                x = blk(x, H, W)
            x = getattr(bb, f"norm{i}")(x).reshape(x.shape[0], H, W, -1).permute(0, 3, 1, 2).contiguous()
            if self.mt and i == self.mt:
                x = (x[:B] + x[B:].flip(3)) / 2
                outs = [(o[:B] + o[B:].flip(3)) / 2 for o in outs]
            if perturb and i <= 2:
                x = self.style(x, force=force, shared=shared)
            if self.sar is not None and i <= len(self.sar):
                x = self.sar[i - 1](x)
            if self.anchor_stats is not None and i in self.anchor_stats:
                # style anchoring: every image's channel statistics are replaced by the stored source anchor, so the
                # downstream network (and the conformal calibration) sees one common style
                mu_s, sig_s = self.anchor_stats[i]
                xf = x.float()
                mu, sig = xf.mean((2, 3), keepdim=True), (xf.var((2, 3), keepdim=True) + 1e-6).sqrt()
                x = ((xf - mu) / sig * sig_s.view(1, -1, 1, 1) + mu_s.view(1, -1, 1, 1)).to(x.dtype)
            outs.append(x)
        return outs

    def _encode_dino(self, x):
        H, W = x.shape[-2:]
        xi = F.interpolate(x, size=(self.dino_in, self.dino_in), mode="bilinear", align_corners=False)
        outs = self.backbone.forward_intermediates(xi, indices=[2, 5, 8, 11], output_fmt="NCHW", intermediates_only=True)
        sizes = [(H // 4, W // 4), (H // 8, W // 8), (H // 16, W // 16), (H // 32, W // 32)]
        return [F.interpolate(o, size=sz, mode="bilinear", align_corners=False) for o, sz in zip(outs, sizes)]

    def scale_logit(self, f4):
        """Predicted log10 lesion-area fraction of the frame."""
        return self.sc_head(torch.cat([f4.mean((2, 3)), f4.amax((2, 3))], 1).float())[:, 0]

    def _blk(self, i, h, film):
        if self.at is not None:
            h = self.at[i](h)
        if film is None:
            return self.blocks[i](h)
        for j, b in enumerate(self.blocks[i]):
            h = b(h)
            g, bt = self.sc_film[2 * i + j](film).to(h.dtype).chunk(2, 1)
            h = h * (1 + g[..., None, None]) + bt[..., None, None]
        return h

    def _decode(self, x, feats=None):
        f1, f2, f3, f4 = feats if feats is not None else self._encode(x, perturb=self.sw)
        if getattr(self, "cf_weight", 0.0):
            self._feats = (f1, f2, f3, f4)
        film = None
        if self.sc:
            self._sc_pred = self.scale_logit(f4)
            z = self._sc_pred.detach()[:, None] * self.sc_freq[None]
            film = self.sc_emb(torch.cat([z.sin(), z.cos()], 1))
        if self.ns:
            f1, f2 = (F.instance_norm(f.float()).to(f.dtype) for f in (f1, f2))
        l = [m(f) for m, f in zip(self.lat, (f1, f2, f3, f4))]
        up0 = lambda i, d: F.interpolate(self.proj[i](d), size=l[i].shape[-2:], mode="bilinear", align_corners=False)
        if self.lg is not None:  # gate the skip with the upsampled decoder signal; return only the gated skip + signal
            def _ug(i, d):
                u = up0(i, d)
                return u + self.lg[i](u, l[i]) - l[i]
            up = _ug
        else:
            up = up0
        d4 = self._blk(3, l[3], film)
        d3 = self._blk(2, l[2] + up(2, d4), film)
        if self.ip:
            l3 = self.heads[2](d3)
            p = torch.sigmoid(l3.float())
            w_f = p / p.sum((2, 3), keepdim=True).clamp_min(1e-3)
            w_b = (1 - p) / (1 - p).sum((2, 3), keepdim=True).clamp_min(1e-3)
            def rescore(i, h):
                v = self.ip_v[i](d3).float()
                pf, pb = (v * w_f).sum((2, 3)), (v * w_b).sum((2, 3))  # (B,32)
                k = F.normalize(self.ip_k[i](h).float(), dim=1)
                sim = torch.stack([(k * F.normalize(q, dim=1)[..., None, None]).sum(1) for q in (pf, pb)], 1)
                return h + self.ip_out[i](sim.to(h.dtype))
            d2 = self._blk(1, rescore(1, l[1] + up(1, d3)), film)
            d1 = self._blk(0, rescore(0, l[0] + up(0, d2)), film)
            logits = [self.heads[0](d1), self.heads[1](d2), l3]
        else:
            d2 = self._blk(1, l[1] + up(1, d3), film)
            d1 = self._blk(0, l[0] + up(0, d2), film)
            logits = [self.heads[0](d1), self.heads[1](d2), self.heads[2](d3)]
        if self.mh:
            hk = logits[0]
            pk = torch.sigmoid(hk.float()).detach()  # (B,K,h,w)
            df = d1.float()
            fg = torch.einsum("bkhw,bchw->bkc", pk, df) / pk.sum((2, 3))[..., None].clamp_min(1e-3)
            bg = torch.einsum("bkhw,bchw->bkc", 1 - pk, df) / (1 - pk).sum((2, 3))[..., None].clamp_min(1e-3)
            z = [fg, bg, pk.mean((2, 3))[..., None], pk.amax((2, 3))[..., None]]
            if self.mh2:
                p3 = F.adaptive_avg_pool2d(pk, d3.shape[-2:])
                d3f = d3.float()
                z += [torch.einsum("bkhw,bchw->bkc", p3, d3f) / p3.sum((2, 3))[..., None].clamp_min(1e-3),
                      torch.einsum("bkhw,bchw->bkc", 1 - p3, d3f) / (1 - p3).sum((2, 3))[..., None].clamp_min(1e-3),
                      (pk * (1 - pk)).mean((2, 3))[..., None] * 4]
                inter = torch.einsum("bkhw,bjhw->bkj", pk, pk)
                ar = pk.sum((2, 3))
                iou = inter / (ar[:, :, None] + ar[:, None, :] - inter).clamp_min(1e-3)
                z += [((iou.sum(2) - 1) / max(self.mh - 1, 1))[..., None]]
            sc = self.mh_score(torch.cat(z, -1)).squeeze(-1)
            self._mh = (hk, sc)
            idx = sc.argmax(1)
            logits[0] = hk.gather(1, idx[:, None, None, None].expand(-1, 1, *hk.shape[-2:]))
        if len(self.heads) == 4:  # h4: deep supervision of the 1/32 decision (where is the polyp)
            logits.append(self.heads[3](d4))
        return logits, d1, f4

    def _region_feat(self, d1, f4):
        return torch.cat([d1, F.interpolate(self.ctx(f4), size=d1.shape[-2:], mode="bilinear", align_corners=False)], 1)

    def forward(self, x):
        return self._decode(x)[0]

    def dx_logit(self, d1, f4):
        g = F.interpolate(self.dx_ctx(f4), size=d1.shape[-2:], mode="bilinear", align_corners=False)
        return self.dx_head(torch.cat([d1, g], 1))

    @staticmethod
    def mine_distractors(prob, yq_np, thr=0.5):
        """Connected regions of the detached prediction (prob > thr) that do not touch the GT -> distractor target."""
        pm = (prob > thr).cpu().numpy().astype(np.uint8)
        out = np.zeros_like(pm, dtype=np.float32)
        for b in range(pm.shape[0]):
            n, lab = cv2.connectedComponents(pm[b], connectivity=8)
            if n <= 1:
                continue
            hit = np.unique(lab[(yq_np[b] > 0) & (lab > 0)])
            fp = (lab > 0) & ~np.isin(lab, hit)
            out[b][fp] = 1.0
        return out

    # ---------------- training ----------------
    def training_step(self, x, y):
        logits, d1, f4 = self._decode(x)
        loss = sum(structure_loss(o.float(), y) for o in logits)
        if self.mh:
            hk, sc = self._mh
            Lk = torch.stack([structure_loss(hk[:, k:k + 1].float(), y, reduce=False)[:, 0] for k in range(self.mh)], 1)
            loss = loss + Lk.min(1).values.mean() + 0.05 * Lk.mean()
            with torch.no_grad():
                yq = F.interpolate(y, size=hk.shape[-2:], mode="area")
                pk = torch.sigmoid(hk.float())
                dk = (2 * (pk * yq).sum((2, 3)) + 1) / (pk.sum((2, 3)) + yq.sum((2, 3)) + 1)
            loss = loss + 0.5 * F.binary_cross_entropy_with_logits(sc.float(), dk)
            if self.mh2:  # ranking: pick the best candidate where the candidates genuinely differ
                spread = dk.max(1).values - dk.min(1).values
                ce = F.cross_entropy(sc.float() * 5, dk.argmax(1), reduction="none")
                loss = loss + 0.5 * (ce * (spread > 0.05).float()).sum() / (spread > 0.05).float().sum().clamp_min(1)
        cf = getattr(self, "cf_weight", 0.0)
        if cf:  # probe: pull single-view encoder features toward the clean mirror-consensus features (detached)
            with torch.no_grad():
                a = self._encode(x, perturb=False)
                b = self._encode(x.flip(3), perturb=False)
                tgt = [(u + v.flip(3)) / 2 for u, v in zip(a, b)]
            for i in (1, 2):  # stages 2 and 3
                fs, ft = self._feats[i].float(), tgt[i].float()
                loss = loss + cf * ((fs - ft) ** 2).mean() / (ft ** 2).mean().clamp_min(1e-6)
        kd = getattr(self, "kd_runs", None)
        if kd:  # distillation from frozen teacher runs (not registered as submodules: excluded from state_dict / swa)
            if "_teachers" not in self.__dict__:
                import json
                from ..baselines.registry import build as _build
                ts = []
                for r in kd:
                    s_ = json.load(open(os.path.join(r, "summary.json")))
                    t = _build(s_["model"])
                    t.load_state_dict(torch.load(os.path.join(r, s_.get("selected", "best.pth")), map_location="cpu"))
                    ts.append(t.to(x.device).eval().requires_grad_(False))
                self.__dict__["_teachers"] = ts
            with torch.no_grad():
                pt = torch.stack([torch.sigmoid(t.predict(x).float()) for t in self.__dict__["_teachers"]]).mean(0)
            for o in logits:
                tq = F.interpolate(pt, size=o.shape[-2:], mode="area")
                loss = loss + self.kd_weight * F.binary_cross_entropy_with_logits(o.float(), tq)
        main = logits[0].detach().float()
        H, W = main.shape[-2:]
        yq = (F.interpolate(y, size=(H, W), mode="area") > 0.5)
        if self.pr:
            pl = self.presence_logit(f4)
            lab = (y.flatten(1).sum(1) > 0).float()
            loss = loss + 0.5 * F.binary_cross_entropy_with_logits(pl, lab)
            st = self.pr_stats
            st["n"] += 1; st["pos"] += int(lab.sum()); st["neg"] += int((1 - lab).sum())
            st["tp"] += int(((pl > 0) & (lab > 0)).sum()); st["tn"] += int(((pl <= 0) & (lab == 0)).sum())
        if self.ep and x.size(0) >= 4:
            loss = loss + self._episode(x, y, main, yq)
        if self.rce:
            # risk sufficiency: z of the clean view AND of a style-perturbed view must both predict the clean
            # prediction's risk curve; shift minimality: the two embeddings must agree
            tgt, msk = risk_curve(torch.sigmoid(main[:, 0]), yq[:, 0])
            z_a, r_a = self.riskemb(f4)
            z_b, r_b = self.riskemb(self._encode(x, perturb=True, force=True)[3])
            lr = sum((F.binary_cross_entropy_with_logits(r.float(), tgt, reduction="none") * msk).sum()
                     / msk.sum().clamp(min=1) for r in (r_a, r_b)) / 2
            li = F.mse_loss(z_a.float(), z_b.float())
            loss = loss + self.risk_weight * lr + self.inv_weight * li
            st = self.rce_stats
            st["n"] += 1; st["inv"] += float(li); st["risk"] += float(lr)
            st["tgt_mean"] += float((tgt * msk).sum() / msk.sum().clamp(min=1))
        yq_np = yq[:, 0].cpu().numpy().astype(np.uint8)
        if self.sdf:
            t = torch.from_numpy(np.stack([sdf_target(m) for m in yq_np]))[:, None].to(x.device)
            loss = loss + self.sdf_weight * F.l1_loss(torch.tanh(self.sdf_head(d1).float()), t)
        if self.sc:
            a = y.flatten(1).mean(1)
            ok = a > 0
            if ok.any():
                t = torch.log10(a[ok].clamp(min=1e-4))
                e = F.smooth_l1_loss(self._sc_pred[ok], t)
                loss = loss + self.sc_weight * e
                self.sc_stats["n"] += 1; self.sc_stats["err"] += float((self._sc_pred[ok] - t).abs().mean())
        if self.el:
            loss = loss + self.el_weight * self._second_look_loss(x, y, main, yq, yq_np)
        if self.dx:
            tgt = torch.from_numpy(self.mine_distractors(torch.sigmoid(main[:, 0]), yq_np))[:, None].to(x.device)
            dl = self.dx_logit(d1, f4).float()
            # balanced BCE: mined false regions vs everything else (GT polyp pixels must stay non-distractor)
            npos = tgt.sum()
            w = torch.where(tgt > 0, 0.5 / npos.clamp(min=1), 0.5 / (tgt.numel() - npos).clamp(min=1))
            loss = loss + self.dx_weight * (F.binary_cross_entropy_with_logits(dl, tgt, reduction="none") * w).sum()
            st = self.dx_stats
            st["n"] += 1; st["img_with_fp"] += int((tgt.flatten(1).sum(1) > 0).sum())
            st["fp_frac"] += float(tgt.mean())
            with torch.no_grad():
                pdx = torch.sigmoid(dl)
                st["dx_on_fp"] += float((pdx * tgt).sum() / npos.clamp(min=1))
                st["dx_on_gt"] += float((pdx * yq.float()).sum() / yq.float().sum().clamp(min=1))
        if not self.rvh:
            return loss
        feat = self._region_feat(d1, f4).float()
        prob_all = torch.sigmoid(main[:, 0])
        bins = {t: (prob_all > t).cpu().numpy().astype(np.uint8) for t in self.cand_thresholds}
        scores, labels = [], []
        for b in range(x.size(0)):
            g = yq_np[b]
            # candidates like those seen at test (p > 0.5) plus lower-threshold regions, which supply realistic
            # model-made negatives even after the segmenter has fitted the training set; GT regions as positives
            cands = [c for t in self.cand_thresholds for c in components(bins[t][b])] + components(g, max_k=3)
            if not cands:
                continue
            m = torch.from_numpy(np.stack(cands)).to(feat.device).float()
            ov = (m * yq[b, 0].float()).flatten(1).sum(1)
            scores.append(self.verifier(feat[b], m, prob_all[b]))
            labels.append((ov >= 1).float())  # any GT overlap = keep (same rule as the component oracle)
        if scores:
            s, t = torch.cat(scores).float(), torch.cat(labels)
            loss = loss + self.rvh_weight * F.binary_cross_entropy_with_logits(s, t)
            st = self.rvh_stats
            st["n_pos"] += int(t.sum()); st["n_neg"] += int((1 - t).sum())
            st["tp"] += int(((s > 0) & (t > 0)).sum()); st["tn"] += int(((s <= 0) & (t == 0)).sum())
        return loss

    def _second_look_loss(self, x, y, main, yq, yq_np):
        """Erase a region of the stage-1 token grid and supervise the re-read with the lesions that remain:
        - the model's own false region (if any, p=0.5)          -> target = all GT lesions;
        - else, in a multi-lesion frame, the largest GT lesion  -> target = the remaining lesions;
        - else the GT lesion                                     -> target = empty (counterfactual frame)."""
        B, (H, W) = x.size(0), main.shape[-2:]
        fp = self.mine_distractors(torch.sigmoid(main[:, 0]), yq_np)
        Ms, keep = np.zeros((B, H, W), np.float32), np.zeros(B, np.float32)
        nb = {"fp": 0, "multi": 0, "gt": 0}
        for b in range(B):
            if fp[b].any() and np.random.rand() < 0.5:
                Ms[b], keep[b] = fp[b], 1.0; nb["fp"] += 1
                continue
            n, lab, st, _ = cv2.connectedComponentsWithStats(yq_np[b].astype(np.uint8), connectivity=8)
            if n > 2:
                j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
                Ms[b], keep[b] = (lab == j), 2.0; nb["multi"] += 1
            else:
                Ms[b] = yq_np[b]; nb["gt"] += 1
        M = F.max_pool2d(torch.from_numpy(Ms)[:, None].to(x.device), 7, 1, 3) > 0  # dilate by 3 tokens (12 px)
        kp = torch.from_numpy(keep).to(x.device).view(B, 1, 1, 1)
        Mu = F.interpolate(M.float(), size=y.shape[-2:], mode="nearest")
        tgt = torch.where(kp == 1, y, torch.where(kp == 2, y * (1 - Mu), torch.zeros_like(y)))
        logits2 = self._decode(x, feats=self._encode(x, perturb=self.sw, tok_mask=M))[0]
        l2 = sum(structure_loss(o.float(), tgt) for o in logits2)
        st = self.el_stats
        st["n"] += 1; st["fp_branch"] += nb["fp"]; st["gt_branch"] += nb["gt"]; st["multi"] = st.get("multi", 0) + nb["multi"]
        st["l2"] += float(l2)
        return l2

    def _episode(self, x, y, main, yq):
        """Shift episode: the second half of the batch is re-rendered as ONE synthetic new hospital (shared
        photometric + shared feature-statistics style). It is always trained with the segmentation loss; with ct,
        the pixel-FNR CRC threshold is calibrated on the clean first half (detached grid search) and the shifted
        half is penalised for (a) soft FNR above alpha at that threshold and (b) 1 - soft Dice at that threshold."""
        h = x.size(0) // 2
        xt, yt_full = hospital_photometric(x[h:]), y[h:]
        # BatchNorm in eval mode for the episode: train-mode BN would re-normalise the shifted half with its own batch
        # statistics and cancel exactly the shared shift we simulate (and double-update the running stats)
        bns = [m for m in self.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.training]
        for m in bns:
            m.eval()
        try:
            lt, _, _ = self._decode(xt, feats=self._encode(xt, perturb=True, force=True, shared=True))
            if self.ct:
                with torch.no_grad():  # clean calibration predictions (no stochastic style), as at deployment
                    lc = self._decode(x[:h], feats=self._encode(x[:h]))[0][0].float()
        finally:
            for m in bns:
                m.train()
        loss = sum(structure_loss(o.float(), yt_full) for o in lt)
        if not self.ct:
            return loss
        G = self.ct_grid.to(x.device)
        with torch.no_grad():
            pc, yc = torch.sigmoid(lc[:, 0]), yq[:h, 0].float()
            npos = yc.flatten(1).sum(1)
            tp = ((pc.flatten(1)[:, None] > G[None, :, None]).float() * yc.flatten(1)[:, None]).sum(2)  # (h, |G|)
            fnr = torch.where(npos[:, None] > 0, 1 - tp / npos.clamp(min=1)[:, None], torch.zeros_like(tp)).mean(0)
            ok = fnr <= self.alpha
            # training-time surrogate of the CRC rule (empirical mean FNR <= alpha; the finite-sample correction is
            # infeasible with h ~ 8 images); if nothing qualifies, the lowest grid threshold is used
            thr = G[int(ok.float().argmax())] if bool(ok.any()) else G[-1]
        yt = yq[h:, 0].float().flatten(1)
        # soft indicator 1[p > thr] with the temperature in LOGIT space (a probability-space temperature cannot reach
        # 1 for thr near 1, which kept the coverage hinge on even for perfect predictions)
        soft = torch.sigmoid((lt[0].float()[:, 0].flatten(1) - torch.logit(thr)) / self.ct_temp)
        npos = yt.sum(1)
        pos = npos > 0
        fnr_t = torch.where(pos, 1 - (soft * yt).sum(1) / npos.clamp(min=1), torch.zeros_like(npos)).mean()
        cov = F.relu(fnr_t - self.alpha)
        dice = 2 * (soft * yt).sum(1) / (soft.sum(1) + npos).clamp(min=1)
        eff = torch.where(pos, 1 - dice, soft.mean(1)).mean()
        st = self.ct_stats
        st["n"] += 1; st["thr"] += float(thr); st["fnr_t"] += float(fnr_t); st["cov"] += float(cov); st["eff"] += float(eff)
        return loss + self.ct_weight * (self.ct_kappa * cov + eff)

    def presence_logit(self, f4):
        f = f4.float()
        return self.presence(torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)).squeeze(1)

    # ---------------- inference ----------------
    @torch.no_grad()
    def presence_prob(self, x):
        return torch.sigmoid(self.presence_logit(self._encode(x)[3]))

    @torch.no_grad()
    def embed(self, x):
        """Certification embedding z (B,d) and predicted risk curve (B,K) in [0,1]; raw GAP(f4) if no RCE."""
        f4 = self._encode(x)[3]
        if not self.rce:
            return f4.float().mean((2, 3)), None
        z, r = self.riskemb(f4)
        return z, torch.sigmoid(r)

    @torch.no_grad()
    def regions(self, x):
        """Returns main logits (B,1,H/4,W/4) and per-image lists of (mask, verification logit)."""
        logits, d1, f4 = self._decode(x)
        main = logits[0].float()
        out = []
        if self.rvh:
            feat = self._region_feat(d1, f4).float()
        for b in range(x.size(0)):
            prob = torch.sigmoid(main[b, 0])
            cands = components((prob > 0.5).cpu().numpy().astype(np.uint8), max_k=16, min_px=1)
            if not cands or not self.rvh:
                out.append([(c, float("inf")) for c in cands])
                continue
            m = torch.from_numpy(np.stack(cands)).to(feat.device).float()
            s = self.verifier(feat[b], m, prob).tolist()
            out.append(list(zip(cands, s)))
        return main, out

    def predict(self, x, tau=None):
        tau = self.tau if tau is None else tau
        if self.dx:
            logits, d1, f4 = self._decode(x)
            ps, pd = torch.sigmoid(logits[0].float()), torch.sigmoid(self.dx_logit(d1, f4).float())
            mode = getattr(self, "dx_mode", "pixel")
            if mode == "off":
                return logits[0].float()
            if mode == "pixel":  # polyp evidence competes with distractor evidence: p = p_seg * (1 - p_dx)
                return torch.logit((ps * (1 - pd)).clamp(1e-6, 1 - 1e-6))
            # component mode: drop a predicted region (p_seg > 0.5) whose mean distractor prob exceeds dx_tau
            out = logits[0].float().clone()
            pm = (ps[:, 0] > 0.5).cpu().numpy().astype(np.uint8)
            pdn = pd[:, 0].cpu().numpy()
            for b in range(pm.shape[0]):
                n, lab = cv2.connectedComponents(pm[b], connectivity=8)
                for j in range(1, n):
                    m = lab == j
                    if pdn[b][m].mean() > getattr(self, "dx_tau", 0.5):
                        out[b, 0][torch.from_numpy(m).to(out.device)] = -6.0
            return out
        if self.el and getattr(self, "el_mode", "off") == "union":
            o = self.forward(x)[0].float()
            M = F.max_pool2d((o > 0).float(), 7, 1, 3) > 0
            o2 = self._decode(x, feats=self._encode(x, tok_mask=M))[0][0].float()
            return torch.where((o2 > 0) & ~M, o2, o)  # add what the second look finds outside the erased region
        if not self.rvh:
            return self.forward(x)[0]
        main, regs = self.regions(x)
        main = main.clone()
        for b, rl in enumerate(regs):
            for m, s in rl:
                if s < tau:
                    mt = torch.from_numpy(m).to(main.device)
                    main[b, 0][mt] = torch.minimum(main[b, 0][mt], torch.full_like(main[b, 0][mt], -6.0))
        return main

    def fuse(self):
        for mod in self.modules():
            if isinstance(mod, RepDW) and mod.fused is None:
                mod.fuse()
        return self
