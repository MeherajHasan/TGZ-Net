"""Decoupled dual-paradigm network: a PVT-x43 (+EMCAD) branch and a ConvNeXt (+EMCAD) branch in ONE model, trained in one
run but with no shared weights, no mid-level fusion and separate losses / gradient clipping, so their cross-centre errors
stay decorrelated (joint mid-fusion co-adapted them, pilot log Ladder 54-56). Inference: one pass through both branches,
probabilities averaged (later: learned arbitration)."""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F


class DisagreementAwareArbiter(nn.Module):
    """Learned per-pixel arbitration between the two decoupled branches. Inputs (detached, so the branches never receive
    its gradient): both logits, |pA - pB| (disagreement) and pA*pB (agreement), at 1/4 resolution; a dilated depthwise
    context stack outputs a trust weight g and a logit correction r (zero-init -> starts exactly at the logit mean):
        z = g * zA + (1 - g) * zB + r,   g = sigmoid(.), both upsampled to full resolution."""

    def __init__(self, c=32):
        super().__init__()
        self.inp = nn.Sequential(nn.Conv2d(4, c, 3, padding=1), nn.BatchNorm2d(c), nn.GELU())
        self.ctx = nn.Sequential(*[nn.Sequential(nn.Conv2d(c, c, 3, padding=d, dilation=d, groups=c), nn.Conv2d(c, c, 1),
                                                 nn.BatchNorm2d(c), nn.GELU()) for d in (1, 2, 4, 8)])
        self.out = nn.Conv2d(c, 2, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, za, zb):
        za, zb = za.detach().float(), zb.detach().float()
        h, w = za.shape[-2:]
        sa, sb = [F.interpolate(z, size=(h // 4, w // 4), mode="bilinear", align_corners=False) for z in (za, zb)]
        pa, pb = torch.sigmoid(sa), torch.sigmoid(sb)
        f = self.ctx(self.inp(torch.cat([sa.clamp(-10, 10) / 5, sb.clamp(-10, 10) / 5, (pa - pb).abs(), pa * pb], 1)))
        gr = F.interpolate(self.out(f), size=(h, w), mode="bilinear", align_corners=False)
        g = torch.sigmoid(gr[:, :1])
        return g * za + (1 - g) * zb + gr[:, 1:]


class PSBN(nn.Module):
    """Paradigm-specific BatchNorm: one BN per encoder paradigm inside a shared decoder; `route` picks the active one."""

    def __init__(self, bn, n, route):
        super().__init__()
        import copy
        self.bns = nn.ModuleList([bn] + [copy.deepcopy(bn) for _ in range(n - 1)])
        self.route = route  # shared dict {"i": k}

    def forward(self, x):
        return self.bns[self.route["i"]](x)


class RoutedMod(nn.Module):
    """Paradigm-specific copy of a light controller module (CAB / SAB / LGAG attention gates) inside the shared decoder."""

    def __init__(self, mod, n, route):
        super().__init__()
        import copy
        self.mods = nn.ModuleList([mod] + [copy.deepcopy(mod) for _ in range(n - 1)])
        self.route = route

    def forward(self, *args, **kw):
        return self.mods[self.route["i"]](*args, **kw)


class RoutedLoRAConv1x1(nn.Module):
    """Shared 1x1 conv + paradigm-routed rank-r residual: W_k = W_shared + B_k A_k (B zero-init, foldable at test)."""

    def __init__(self, conv, n, route, r=8):
        super().__init__()
        self.conv, self.route = conv, route
        ci, co = conv.in_channels, conv.out_channels
        rr = min(r, ci // 2, co // 2)
        self.A = nn.ParameterList([nn.Parameter(torch.empty(rr, ci, 1, 1)) for _ in range(n)])
        self.B = nn.ParameterList([nn.Parameter(torch.zeros(co, rr, 1, 1)) for _ in range(n)])
        for a in self.A:
            nn.init.kaiming_uniform_(a, a=5 ** 0.5)

    def forward(self, x):
        k = self.route["i"]
        w = self.conv.weight + torch.einsum("orij,rcij->ocij", self.B[k], self.A[k])
        bias = None if self.conv.bias is None else self.conv.bias.to(x.dtype)
        return F.conv2d(x, w.to(x.dtype), bias, self.conv.stride, self.conv.padding, self.conv.dilation, self.conv.groups)


class RoutedDecoder(nn.Module):
    """View of the ONE shared decoder for paradigm k: sets the PSBN route; with stop_grad the shared conv weights take no
    gradient from this paradigm (it adapts only through its encoder, adapters, its own BN and heads)."""

    def __init__(self, dec, route, k, stop_grad=False):
        super().__init__()
        self.route, self.k, self.stop_grad = route, k, stop_grad
        if k == 0:
            self.dec = dec  # registered once (under branch a): no duplicate parameters / state_dict keys
        else:
            self.__dict__["_dec"] = dec  # plain reference; moved / switched train-eval through branch a

    def _shared(self):
        return self.dec if self.k == 0 else self.__dict__["_dec"]

    def forward(self, *args):
        self.route["i"] = self.k
        dec = self._shared()
        if not (self.stop_grad and self.training):
            return dec(*args)
        shared = [p for n, p in dec.named_parameters() if ".bns." not in n and p.requires_grad]
        for p in shared:
            p.requires_grad_(False)
        try:
            return dec(*args)
        finally:
            for p in shared:
                p.requires_grad_(True)


class AdaptedBackbone(nn.Module):
    """Encoder of paradigm k followed by 1x1 conv+BN adapters onto the shared decoder's channel widths."""

    def __init__(self, bb, cin, cout):
        super().__init__()
        self.bb = bb
        self.ad = nn.ModuleList([nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o)) for i, o in zip(cin, cout)])

    def forward(self, x):
        return [a(f) for a, f in zip(self.ad, self.bb(x))]


def share_decoder(a, b, stop_grad=False, psbn=True, ext=None):
    """Paradigm-Routed Shared Decoder: branch b drops its own EMCAD decoder and routes its (adapted) pyramid through
    branch a's decoder, whose BatchNorms become paradigm-specific. Each branch keeps its own output heads / SDF head."""
    dec, route = a.base.net.decoder, {"i": 0}
    if ext == "sdgt":  # PS-Gate: paradigm-specific attention / skip-gate controllers, shared MSCB/EUCB filter bank
        for attr in ("cab4", "cab3", "cab2", "cab1", "sab", "lgag3", "lgag2", "lgag1"):
            setattr(dec, attr, RoutedMod(getattr(dec, attr), 2, route))
    for name, m in (list(dec.named_modules()) if psbn else []):  # psbn=False: ablation with ONE shared BN bank
        if ".mods." in name or name.endswith(".mods") or isinstance(m, RoutedMod):
            continue  # already paradigm-private
        for cn, c in list(m.named_children()):
            if isinstance(c, nn.BatchNorm2d):
                setattr(m, cn, PSBN(c, 2, route))
    if ext == "sdlora":  # PS-LoRA: rank-8 paradigm residuals on the shared 1x1 pointwise convs of MSCB / EUCB
        for name, m in list(dec.named_modules()):
            if any(k in name for k in ("mscb", "eucb")):
                for cn, c in list(m.named_children()):
                    if isinstance(c, nn.Conv2d) and c.kernel_size == (1, 1) and c.groups == 1:
                        setattr(m, cn, RoutedLoRAConv1x1(c, 2, route, r=8))
    na, nb = a.base.net, b.base.net
    ca = [na.out_head1.in_channels, na.out_head2.in_channels, na.out_head3.in_channels, na.out_head4.in_channels]
    enc_a = [64, 128, 320, 512]  # PVT-v2-B2 pyramid widths (1/4 .. 1/32) that the shared decoder expects
    cb_enc = nb.backbone.feature_info.channels()
    nb.backbone = AdaptedBackbone(nb.backbone, cb_enc, enc_a)
    for i, c in zip((1, 2, 3, 4), ca):
        setattr(nb, f"out_head{i}", nn.Conv2d(c, 1, 1))
    dec.mscb1._forward_hooks.clear()  # SDF feature hooks, gated by the route so a branch only stores its own pass
    if getattr(a, "sdf", False):
        dec.mscb1.register_forward_hook(lambda m, i, o: a._feat_hook(m, i, o) if route["i"] == 0 else None)
    if getattr(b, "sdf", False):
        b.sdf_head = nn.Conv2d(ca[0], 1, 1)
        dec.mscb1.register_forward_hook(lambda m, i, o: b._feat_hook(m, i, o) if route["i"] == 1 else None)
    na.decoder = RoutedDecoder(dec, route, 0)
    nb.decoder = RoutedDecoder(dec, route, 1, stop_grad)


DEEP = ("mscb4", "cab4", "eucb3", "lgag3", "mscb3", "cab3")  # EMCAD 1/32 + 1/16 stages (~92% of decoder params)


class SplitDecoder(nn.Module):
    """Split-depth PRSD view for paradigm b: the deep 1/32 + 1/16 stages are branch a's (shared, PSBN-routed) modules,
    reached through 1x1 conv+BN adapters; the 1/8 + 1/4 stages stay private at b's native widths. `gt`: b keeps
    private copies of the deep attention gates (CAB / LGAG). The shared modules are referenced, not registered."""

    def __init__(self, dec_a, dec_b, route, cin, gt=False):
        super().__init__()
        import copy
        self.__dict__["_a"] = dec_a
        self.route = route
        self.ad4 = nn.Sequential(nn.Conv2d(cin[3], 512, 1, bias=False), nn.BatchNorm2d(512))
        self.ad3 = nn.Sequential(nn.Conv2d(cin[2], 320, 1, bias=False), nn.BatchNorm2d(320))
        self.gates = nn.ModuleDict({k: copy.deepcopy(getattr(dec_a, k)) for k in ("cab4", "lgag3", "cab3")}) if gt else None
        from lib.decoders import EUCB
        self.eucb2 = EUCB(in_channels=320, out_channels=cin[1], kernel_size=3, stride=1)
        for k in ("sab", "lgag2", "mscb2", "cab2", "eucb1", "lgag1", "mscb1", "cab1"):
            setattr(self, k, getattr(dec_b, k))

    def _m(self, k):
        return self.gates[k] if self.gates is not None and k in self.gates else getattr(self.__dict__["_a"], k)

    def forward(self, x, skips):
        self.route["i"] = 1
        x, s3 = self.ad4(x), self.ad3(skips[0])
        d4 = self._m("cab4")(x) * x
        d4 = self.sab(d4) * d4
        d4 = self._m("mscb4")(d4)
        d3 = self._m("eucb3")(d4)
        d3 = d3 + self._m("lgag3")(g=d3, x=s3)
        d3 = self._m("cab3")(d3) * d3
        d3 = self.sab(d3) * d3
        d3 = self._m("mscb3")(d3)
        d2 = self.eucb2(d3)
        d2 = d2 + self.lgag2(g=d2, x=skips[1])
        d2 = self.cab2(d2) * d2
        d2 = self.sab(d2) * d2
        d2 = self.mscb2(d2)
        d1 = self.eucb1(d2)
        d1 = d1 + self.lgag1(g=d1, x=skips[2])
        d1 = self.cab1(d1) * d1
        d1 = self.sab(d1) * d1
        d1 = self.mscb1(d1)
        return [d4, d3, d2, d1]


def split_share_decoder(a, b, gt=False):
    """Split-depth PRSD: share only the deep EMCAD stages (PSBN on their BNs); 1/8 and 1/4 stages stay paradigm-private."""
    dec, route = a.base.net.decoder, {"i": 0}
    for k in DEEP:
        if gt and k in ("cab4", "lgag3", "cab3"):
            continue  # gates are paradigm-private under gt: a keeps its own, b gets a copy (no PSBN needed)
        for name, m in list(getattr(dec, k).named_modules()):
            for cn, c in list(m.named_children()):
                if isinstance(c, nn.BatchNorm2d):
                    setattr(m, cn, PSBN(c, 2, route))
    na, nb = a.base.net, b.base.net
    nb.decoder = SplitDecoder(dec, nb.decoder, route, nb.backbone.feature_info.channels(), gt=gt)
    nb.out_head4, nb.out_head3 = nn.Conv2d(512, 1, 1), nn.Conv2d(320, 1, 1)
    na.decoder = RoutedDecoder(dec, route, 0)


class DualPlug(nn.Module):
    def __init__(self, a, b, daa=False, up=1.0, shared=None, clip3=False, fov=False, freeze_a=False, uw=False, ge=False):
        super().__init__()
        self.freeze_a = freeze_a  # "fza": PVT branch frozen (weights + BN stats); used to fine-tune the CNN for the zoom
        self.ge = ge              # "ge": simulated guide errors while the CNN is trained with the zoom (fovea.guide_errors)
        self.uw = uw              # "uw": extra loss on the CNN logit mapped back to the original frame (unwarp space)
        self.fov = bool(fov)  # "fov": PVT-guided foveated magnification of the CNN branch's input (train + test, 0 params)
        self.fov_kw = dict(fov) if isinstance(fov, dict) else {}  # fovea_grids kwargs, e.g. {"a_ref": 0.05, "dil": 33}
        self.fov_p = self.fov_kw.pop("p_train", 1.0)  # training: zoom each frame with prob p (rest stay native); test: always
        self.fov_gamma = self.fov_kw.pop("gamma", 0.0)  # >0: Jacobian-weighted fusion (trust the zoomed CNN inside the fovea)
        self.clip3 = clip3 and shared is not None  # "c3": shared decoder clipped as its own group
        self.a, self.b = a, b  # PlugIn models (each owns its recipe: DSU hooks, SDF head, losses)
        self.split = shared in ("sdd", "sddgt")
        self.shared_keys = tuple(k for k in DEEP if not (shared == "sddgt" and k in ("cab4", "lgag3", "cab3")))
        if self.split:
            split_share_decoder(a, b, gt=shared == "sddgt")
        elif shared is not None:  # "sd": shared decoder + paradigm-specific BN; "sdg": + stop-grad from b; "sdn": no PSBN
            share_decoder(a, b, stop_grad=shared == "sdg", psbn=shared != "sdn",
                          ext=shared if shared in ("sdgt", "sdlora") else None)
        self.up = up  # resolution asymmetry: the CNN branch sees the frame up-sampled by this factor (train + test)
        self.daa = DisagreementAwareArbiter() if daa else None
        for k in ("sa", "swa", "zo", "zo_ver"):
            setattr(self, k, getattr(a, k))
        self._checkpoint()

    def _checkpoint(self):
        """Activation checkpointing in both encoders (exact; LayerNorm only) so bs16 at 448 px fits in 12 GB."""
        from torch.utils.checkpoint import checkpoint
        pvt = self.a.base.net.backbone
        for blocks in (pvt.block1, pvt.block2, pvt.block3):
            for blk in blocks:
                blk.forward = (lambda x, H, W, f=blk.forward, b=blk:
                               checkpoint(f, x, H, W, use_reentrant=False) if b.training else f(x, H, W))
        self._cnn_stages = [st for n, st in self.b.base.net.backbone.named_modules()
                            if n.split(".")[-1].startswith("stages_") and hasattr(st, "grad_checkpointing")]

    def train(self, mode=True):
        """timm checkpoints whenever grad_checkpointing is set (even in eval): enable it only while training."""
        super().train(mode)
        for st in self._cnn_stages:
            st.grad_checkpointing = mode
        if self.freeze_a:
            self.a.eval()
            for p in self.a.parameters():
                p.requires_grad_(False)
        return self

    def branch_params(self):
        """Disjoint per-branch clipping groups; with a shared decoder its paradigm-b BNs (.bns.1.) go to group b."""
        ga, gb = [], list(self.b.parameters())
        b_toks = (".bns.1.", ".mods.1.", ".A.1", ".B.1")  # paradigm-b private parts of the shared decoder
        for n, p in self.a.named_parameters():
            (gb if any(t in n for t in b_toks) else ga).append(p)
        if self.clip3:  # shared (non-private) decoder params get their own clip group, so PVT's group is not throttled
            a_toks = (".bns.0.", ".mods.0.", ".A.0", ".B.0")
            sh = {id(p) for n, p in self.a.named_parameters()
                  if ".decoder.dec." in n and not any(t in n for t in a_toks + b_toks)
                  and (not self.split or any(f".decoder.dec.{k}." in n for k in self.shared_keys))}
            gs = [p for p in ga if id(p) in sh]
            ga = [p for p in ga if id(p) not in sh]
            g = [ga, gb, gs]
        else:
            g = [ga, gb]
        return g + ([list(self.daa.parameters())] if self.daa is not None else [])

    def _up(self, x, mask=False):
        if self.up == 1.0:
            return x
        h = int(round(x.shape[-1] * self.up / 32) * 32)
        x = F.interpolate(x, size=(h, h), mode="bilinear", align_corners=False)
        return (x > 0.5).float() if mask else x

    def _pred_b(self, x):
        z = self.b.predict(self._up(x))
        return z if self.up == 1.0 else F.interpolate(z.float(), size=x.shape[-2:], mode="bilinear", align_corners=False)

    def _fov_grids(self, za, x):
        from .fovea import fovea_grids
        pa = torch.sigmoid(za.detach().float())
        if pa.shape[-2:] != x.shape[-2:]:
            pa = F.interpolate(pa, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return fovea_grids(pa, **self.fov_kw, extras=True)

    def training_step(self, x, y):
        if self.fov and self.fov_p > 0:  # PVT pass first; its detached prob map magnifies small polyps for the CNN pass
            from .fovea import warp
            la = self.a.training_step(x, y)
            self._fov_steps = getattr(self, "_fov_steps", 0) + 1
            if self._fov_steps <= (0 if self.freeze_a else 225):  # ~5-epoch identity warm-up (720 imgs / bs16 = 45 steps/epoch) while PVT is untrained
                return la + self.b.training_step(x, y)
            za = self._last(self.a)
            if self.fov_p < 1:  # stochastic zoom: the CNN keeps seeing native-scale frames too
                keep = torch.rand(za.shape[0], device=za.device) < self.fov_p
                za = torch.where(keep[:, None, None, None], za, torch.full_like(za, -20.0))
            if self.ge:
                from .fovea import guide_errors
                za = guide_errors(za)
            gw, gu = self._fov_grids(za, x)[:2]
            y4 = y if y.dim() == 4 else y[:, None]
            yw = (warp(y4.float(), gw) > 0.5).to(y.dtype)
            lb = self.b.training_step(warp(x, gw), yw if y.dim() == 4 else yw[:, 0])
            if self.uw:  # judge the CNN where it is used: after un-warping, against the original mask
                from ..losses.structure import structure_loss
                zb = F.interpolate(self._last(self.b).float(), size=x.shape[-2:], mode="bilinear", align_corners=False)
                lb = lb + structure_loss(warp(zb, gu), y4.float())
            return (la.detach() * 0 if self.freeze_a else la) + lb
        lb = self.b.training_step(self._up(x), self._up(y, mask=True))
        if self.daa is None:
            return self.a.training_step(x, y) + lb
        from ..losses.structure import structure_loss
        la = self.a.training_step(x, y)
        za, zb = self._last(self.a), self._last(self.b)  # final logits of the forward passes just made
        if zb.shape[-2:] != za.shape[-2:]:  # up != 1: branch b ran at a larger size
            zb = F.interpolate(zb.float(), size=za.shape[-2:], mode="bilinear", align_corners=False)
        return la + lb + structure_loss(self.daa(za, zb), y)

    @staticmethod
    def _last(m):
        return m._last_out

    def forward(self, x):
        return self.predict(x)

    def predict(self, x):
        if self.daa is not None:
            return self.daa(self.a.predict(x), self._pred_b(x))
        if self.fov:  # p_train = 0: trained as a plain dual, zoom pathway switched on at inference
            from .fovea import warp
            up = lambda z: F.interpolate(z.float(), size=x.shape[-2:], mode="bilinear", align_corners=False)
            za = self.a.predict(x)
            fdir = os.environ.get("FOV_DIR", "ab")  # ablation of the routing direction: ab = PVT guides, CNN zoomed (ours);
            if fdir in ("a_only", "b_only", "bz_only"):  # one branch of the trained dual on its own (bz: CNN with the zoom)
                if fdir == "a_only":
                    return up(za)
                if fdir == "b_only":
                    return up(self.b.predict(x))
                gw, gu = self._fov_grids(za, x)[:2]
                q = warp(torch.sigmoid(up(self.b.predict(warp(x, gw)))), gu).clamp(1e-6, 1 - 1e-6)
                return torch.log(q) - torch.log1p(-q)
            if fdir != "ab":                         # ba = CNN guides, PVT zoomed; both = PVT guides, both zoomed (2nd PVT pass)
                zb = self.b.predict(x)
                g, s = (zb, self.a) if fdir == "ba" else (za, self.a)
                gw, gu = self._fov_grids(g, x)[:2]
                pz = warp(torch.sigmoid(up(s.predict(warp(x, gw)))), gu)
                if fdir == "ba":
                    pa, pb = pz, torch.sigmoid(up(zb))
                else:
                    pa, pb = pz, warp(torch.sigmoid(up(self.b.predict(warp(x, gw)))), gu)
                from .fovea import fuse_logit
                return fuse_logit(pa, pb)
            gw, gu, M, J = self._fov_grids(za, x)
            pa = torch.sigmoid(up(za))
            if not getattr(self, "fov_always", False) and bool((M <= 1).all()):  # nothing small: skip warps (fov_always: benchmark worst case)
                pb = torch.sigmoid(up(self.b.predict(x)))
            else:
                pb = warp(torch.sigmoid(up(self.b.predict(warp(x, gw)))), gu)
            if self.fov_gamma > 0:
                wb = J.clamp_min(1e-3).pow(self.fov_gamma).clamp(0.5, 1.5)
                from .fovea import fuse_logit
                return fuse_logit(pa, pb, wb)
        else:
            pa, pb = torch.sigmoid(self.a.predict(x).float()), torch.sigmoid(self._pred_b(x).float())
        if os.environ.get("FUSE") in ("logit", "poe"):  # logit = mean of branch logits; poe = their sum (product of experts)
            lg = lambda q: torch.log(q.clamp(1e-6, 1 - 1e-6)) - torch.log1p(-q.clamp(1e-6, 1 - 1e-6))
            if os.environ["FUSE"] == "poe":  # optional branch weight w (PVT) and bias b, both picked on Kvasir-val-half only
                w, b = float(os.environ.get("FUSE_W", 0.5)), float(os.environ.get("FUSE_B", 0.0))
                return 2 * (w * lg(pa) + (1 - w) * lg(pb)) + b
            return (lg(pa) + lg(pb)) / 2
        p = ((pa + pb) / 2).clamp(1e-6, 1 - 1e-6)
        if os.environ.get("FUSE") == "hyb":  # decision of the probability mean, confidence of the product of experts
            lg = lambda q: torch.log(q.float().clamp(1e-6, 1 - 1e-6)) - torch.log1p(-q.float().clamp(1e-6, 1 - 1e-6))
            s = lg(p)
            return torch.where(s >= 0, 1.0, -1.0) * (lg(pa) + lg(pb)).abs().clamp_min(1e-4)
        if os.environ.get("FUSE") == "sharp":  # decisions of the probability mean, on the product-of-experts logit scale (x2)
            return float(os.environ.get("FUSE_K", 2)) * (torch.log(p.float()) - torch.log1p(-p.float()))
        return torch.log(p) - torch.log1p(-p)


def share_decoder_k(a, others):
    """K-paradigm PRSD: branches `others` route their adapted pyramids through branch a's ONE EMCAD decoder, whose
    BatchNorms become K-way paradigm-specific (PSBN). Each branch keeps its own output heads / SDF head."""
    dec, route, n = a.base.net.decoder, {"i": 0}, 1 + len(others)
    for name, m in list(dec.named_modules()):
        for cn, c in list(m.named_children()):
            if isinstance(c, nn.BatchNorm2d):
                setattr(m, cn, PSBN(c, n, route))
    na = a.base.net
    ca = [na.out_head1.in_channels, na.out_head2.in_channels, na.out_head3.in_channels, na.out_head4.in_channels]
    enc_a = [64, 128, 320, 512]
    dec.mscb1._forward_hooks.clear()  # SDF feature hooks, gated by the route so a branch only stores its own pass
    if getattr(a, "sdf", False):
        dec.mscb1.register_forward_hook(lambda m, i, o: a._feat_hook(m, i, o) if route["i"] == 0 else None)
    for k, b in enumerate(others, 1):
        nb = b.base.net
        nb.backbone = AdaptedBackbone(nb.backbone, nb.backbone.feature_info.channels(), enc_a)
        for i, c in zip((1, 2, 3, 4), ca):
            setattr(nb, f"out_head{i}", nn.Conv2d(c, 1, 1))
        if getattr(b, "sdf", False):
            b.sdf_head = nn.Conv2d(ca[0], 1, 1)
            dec.mscb1.register_forward_hook(lambda m, i, o, b=b, k=k: b._feat_hook(m, i, o) if route["i"] == k else None)
        nb.decoder = RoutedDecoder(dec, route, k)
    na.decoder = RoutedDecoder(dec, route, 0)


class TriPlug(DualPlug):
    """Three decoupled paradigms (PVT-x43 transformer + two CNN families), probabilities averaged. shared="sd": Tri-PRSD,
    both CNN branches run through the PVT branch's ONE decoder with 3-way PSBN; otherwise each keeps its own decoder."""

    def __init__(self, a, b, c, shared=None, clip3=False):
        nn.Module.__init__(self)
        self.a, self.b, self.c = a, b, c
        self.shared, self.clip3, self.split, self.up, self.daa = shared, clip3 and shared is not None, False, 1.0, None
        if shared == "sd":
            share_decoder_k(a, [b, c])
        for k in ("sa", "swa", "zo", "zo_ver"):
            setattr(self, k, getattr(a, k))
        self._checkpoint()

    def _checkpoint(self):
        super()._checkpoint()
        from torch.utils.checkpoint import checkpoint
        bbc = self.c.base.net.backbone
        bbc = getattr(bbc, "bb", bbc)
        st = [m for n, m in bbc.named_modules() if n.split(".")[-1].startswith("stages_") and hasattr(m, "grad_checkpointing")]
        if st:  # ConvNeXt-family third branch
            self._cnn_stages += st
        elif hasattr(bbc, "blocks"):  # EfficientNet features: checkpoint each MBConv stage while training
            for stage in bbc.blocks:
                stage.forward = (lambda x, f=stage.forward, s=stage:
                                 checkpoint(f, x, use_reentrant=False) if s.training and torch.is_grad_enabled() else f(x))

    def branch_params(self):
        ga, gb, gc, gs = [], list(self.b.parameters()), list(self.c.parameters()), []
        for n, p in self.a.named_parameters():
            if ".bns.1." in n:
                gb.append(p)
            elif ".bns.2." in n:
                gc.append(p)
            elif self.clip3 and ".decoder.dec." in n and ".bns.0." not in n:
                gs.append(p)
            else:
                ga.append(p)
        return [g for g in (ga, gb, gc, gs) if g]

    def training_step(self, x, y):
        return self.a.training_step(x, y) + self.b.training_step(x, y) + self.c.training_step(x, y)

    def predict(self, x):
        p = sum(torch.sigmoid(m.predict(x).float()) for m in (self.a, self.b, self.c)) / 3
        p = p.clamp(1e-6, 1 - 1e-6)
        return torch.log(p) - torch.log1p(-p)
