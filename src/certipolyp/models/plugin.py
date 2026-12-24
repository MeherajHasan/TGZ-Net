"""Model-agnostic training plug-ins (zero inference cost), applied to an existing segmenter via forward hooks:

  sw  : feature-statistics (style) perturbation on the outputs of early encoder stages (DSU-style, training only)
  sdf : auxiliary signed-distance head on the final decoder feature map (training only, dropped at inference)
  ctr : lesion-centre head on the same feature map: scale-adaptive Gaussian at every lesion centroid, focal loss
        normalised per LESION (instance-balanced, so a 0.2%-area polyp weighs as much as a 30% one). With
        rescue=True, centre peaks the mask misses are re-opened at inference (centre-guided rescue).

Used to test whether the gains measured on our own decoder transfer to other architectures (e.g. EMCAD).
"""
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..losses.structure import structure_loss
from .segverify import sdf_target


def _dsu(x, eps=1e-6):
    """DSU on (B,C,H,W) or token (B,N,C) tensors: resample per-instance channel mean/std."""
    tokens = x.dim() == 3
    xf = x.float()
    dims = (1,) if tokens else (2, 3)
    mu = xf.mean(dims, keepdim=True)
    sig = (xf.var(dims, keepdim=True) + eps).sqrt()
    s_mu = (mu.var(0, keepdim=True) + eps).sqrt()
    s_sig = (sig.var(0, keepdim=True) + eps).sqrt()
    mu2 = mu + torch.randn_like(mu) * s_mu
    sig2 = (sig + torch.randn_like(sig) * s_sig).clamp(min=eps)
    return (((xf - mu) / sig) * sig2 + mu2).to(x.dtype)


class PlugIn(nn.Module):
    def __init__(self, base, style_modules=(), feat_module=None, feat_ch=None, sw=False, sdf=False, p=0.5,
                 sdf_weight=0.5, ctr=False, ctr_weight=1.0):
        super().__init__()
        self.base, self.sw, self.sdf, self.p, self.sdf_weight = base, sw, sdf, p, sdf_weight
        self.ctr, self.ctr_weight, self.rescue, self.rescue_tau = ctr, ctr_weight, False, 0.3
        self.pred_index = getattr(base, "pred_index", -1)
        self.edge_index = getattr(base, "edge_index", None)
        mods = dict(base.named_modules())
        if sw:
            for n in style_modules:
                mods[n].register_forward_hook(self._style_hook)
        if sdf:
            self.sdf_head = nn.Conv2d(feat_ch, 1, 1)
        if ctr:
            self.ctr_head = nn.Sequential(nn.Conv2d(feat_ch, feat_ch, 3, padding=1), nn.ReLU(inplace=True),
                                          nn.Conv2d(feat_ch, 1, 1))
            nn.init.constant_(self.ctr_head[-1].bias, -2.19)  # prior 0.1 (CenterNet)
        if sdf or ctr:
            mods[feat_module].register_forward_hook(self._feat_hook)
        self._feat = None

    def _style_hook(self, _m, _i, out):
        if self.training and x_is_tensor(out) and out.size(0) > 1 and torch.rand(1).item() < self.p:
            return _dsu(out)
        return None

    def _feat_hook(self, _m, _i, out):
        if self.training or self.rescue:
            self._feat = out

    def forward(self, x):
        return self.base(x)

    def predict(self, x):
        logit = self.base.predict(x)
        if not (self.ctr and self.rescue) or self._feat is None:
            return logit
        heat = torch.sigmoid(self.ctr_head(self._feat.float()))
        self._feat = None
        heat = F.interpolate(heat, size=logit.shape[-2:], mode="bilinear", align_corners=False)
        k = max(3, logit.shape[-1] // 8) | 1  # local window ~1/8 of the frame: small-lesion scale
        lm = F.max_pool2d(heat, k, 1, k // 2)
        blob = (heat >= 0.5 * lm) & (lm > self.rescue_tau)  # half-maximum region around each confident centre
        return torch.where(blob, torch.maximum(logit.float(), torch.full_like(heat, 0.5)), logit.float())

    @staticmethod
    def centre_target(yq):
        """yq: (H,W) uint8 lesion mask at feature resolution -> Gaussian centre heatmap and number of lesions."""
        n, lab, st, cen = cv2.connectedComponentsWithStats(yq, connectivity=8)
        H, W = yq.shape
        gy, gx = np.mgrid[0:H, 0:W]
        hm = np.zeros((H, W), np.float32)
        for j in range(1, n):
            sig = max(1.0, 0.25 * np.sqrt(st[j, cv2.CC_STAT_AREA]))  # scale-adaptive spread
            cx, cy = cen[j]
            g = np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / (2 * sig ** 2))
            g[int(round(min(cy, H - 1))), int(round(min(cx, W - 1)))] = 1.0
            hm = np.maximum(hm, g)
        return hm, n - 1

    def training_step(self, x, y):
        outs = self.base(x)
        segs = self.base.seg_outputs(outs) if hasattr(self.base, "seg_outputs") else outs
        loss = sum(structure_loss(o.float(), y) for o in segs)
        self._last_out = segs[self.pred_index]  # final logit of this pass (read by DualPlug's arbiter)
        f = self._feat
        if self.sdf and f is not None:
            yq = (F.interpolate(y, size=f.shape[-2:], mode="area") > 0.5)[:, 0].cpu().numpy().astype(np.uint8)
            t = torch.from_numpy(np.stack([sdf_target(m) for m in yq]))[:, None].to(x.device)
            loss = loss + self.sdf_weight * F.l1_loss(torch.tanh(self.sdf_head(f).float()), t)
        if self.ctr and f is not None:
            # max-pool keeps lesions smaller than one feature cell
            yq = (F.adaptive_max_pool2d(y, f.shape[-2:]) > 0.5)[:, 0].cpu().numpy().astype(np.uint8)
            tg = [self.centre_target(m) for m in yq]
            t = torch.from_numpy(np.stack([a for a, _ in tg]))[:, None].to(x.device)
            nles = max(1, sum(b for _, b in tg))
            pr = torch.sigmoid(self.ctr_head(f).float()).clamp(1e-4, 1 - 1e-4)
            pos = t.eq(1).float()
            fl = -(pos * (1 - pr) ** 2 * pr.log() + (1 - pos) * (1 - t) ** 4 * pr ** 2 * (1 - pr).log()).sum() / nles
            loss = loss + self.ctr_weight * fl
        self._feat = None
        iq = getattr(getattr(self.base, "net", None), "_iq", None)
        if iq is not None:  # instance-query head: Hungarian-matched mask + objectness losses
            from .emx_blocks import InstanceQueryHead
            loss = loss + InstanceQueryHead.loss(iq[0], iq[1], y)
            self.base.net._iq = None
        dv = getattr(getattr(self.base, "net", None), "_div", None)
        if dv is not None:  # negative correlation learning: penalise errors the two branches make together
            em, ec = torch.sigmoid(dv[0].float()) - y, torch.sigmoid(dv[1].float()) - y
            loss = loss + self.base.net._nc * (em * ec).mean() * 4
            self.base.net._div = None
        kd = getattr(self, "kd_runs", None)
        if kd:  # same ensemble distillation as SegVerify (teachers kept outside the module tree)
            if "_teachers" not in self.__dict__:
                import json
                import os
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
            for o in segs:
                tq = F.interpolate(pt, size=o.shape[-2:], mode="area") if o.shape[-2:] != pt.shape[-2:] else pt
                loss = loss + self.kd_weight * F.binary_cross_entropy_with_logits(o.float(), tq)
        return loss


def x_is_tensor(o):
    return isinstance(o, torch.Tensor)


# base name -> (early encoder modules for sw, final decoder feature module for sdf, its channels)
PLUG = {"emcad_b0": (("net.backbone.norm1", "net.backbone.norm2"), "net.decoder.mscb1", 32),
        "emcad_b2": (("net.backbone.norm1", "net.backbone.norm2"), "net.decoder.mscb1", 64)}
