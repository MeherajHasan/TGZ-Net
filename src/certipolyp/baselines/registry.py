"""Baseline registry. Every model is wrapped to return a list of logit maps; `pred_index` selects the map (or 'sum')
used at inference, following each official test script. Official code lives in third_party/ (see
scripts/setup_third_party.sh); hard-coded pretrained paths are satisfied by running the constructor inside
weights/compat/, which mirrors the expected relative layout with symlinks."""
import contextlib
import importlib
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
TP, W = os.path.join(ROOT, "third_party"), os.path.join(ROOT, "weights")


def _compat_dir():
    c = os.path.join(W, "compat")
    links = {"pretrained_pth/pvt_v2_b2.pth": "pvt_v2_b2.pth", "pretrained_pth/pvt/pvt_v2_b2.pth": "pvt_v2_b2.pth",
             "pretrained_pth/pvt/pvt_v2_b0.pth": "pvt_v2_b0.pth",
             "lib/res2net50_v1b_26w_4s-3cf99910.pth": "res2net50_v1b_26w_4s-3cf99910.pth"}
    for dst, src in links.items():
        d = os.path.join(c, dst)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        if not os.path.lexists(d):
            os.symlink(os.path.join(W, src), d)
    return c


@contextlib.contextmanager
def repo(path):
    """Import from a third-party repo whose package is called `lib`, then restore sys.path/sys.modules/cwd."""
    for k in [k for k in sys.modules if k == "lib" or k.startswith("lib.") or k == "utils" or k.startswith("utils.")]:
        del sys.modules[k]
    sys.path.insert(0, path)
    cwd = os.getcwd()
    os.chdir(_compat_dir())
    try:
        yield
    finally:
        os.chdir(cwd)
        sys.path.remove(path)


class Wrapped(nn.Module):
    def __init__(self, net, pred_index=-1, edge_index=None):
        super().__init__()
        self.net, self.pred_index, self.edge_index = net, pred_index, edge_index

    def forward(self, x):
        out = self.net(x)
        if isinstance(out, torch.Tensor):
            out = [out]
        elif hasattr(out, "logits"):
            out = [out.logits]
        return list(out)

    def seg_outputs(self, outs):
        return [o for i, o in enumerate(outs) if i != self.edge_index]

    def predict(self, x):
        outs = self.forward(x)
        segs = self.seg_outputs(outs)
        if self.pred_index == "sum":
            size = max((o.shape[-2:] for o in segs), key=lambda s: s[0])
            return sum(F.interpolate(o, size=size, mode="bilinear", align_corners=False) for o in segs)
        return outs[self.pred_index]


def _fov_kw(tok):
    """dual token fov[d<dil>][a<a_ref*100>][e<fill*100>][m<m_max*10>][p<train prob*100>][g<gamma*10>], e.g. fovd65a05p0
    (area rule) or fovd65e80m20p0 (extent rule); False if absent."""
    import re
    t = next((t for t in tok if re.fullmatch(r"fov(d\d+)?(a\d+)?(e\d+)?(m\d+)?(p\d+)?(g\d+)?", t)), None)
    if t is None:
        return False
    m = re.fullmatch(r"fov(?:d(\d+))?(?:a(\d+))?(?:e(\d+))?(?:m(\d+))?(?:p(\d+))?(?:g(\d+))?", t)
    kw = {}
    if m.group(3):
        kw["a_ref"], kw["fill"] = None, int(m.group(3)) / 100
    if m.group(4):
        kw["m_max"] = int(m.group(4)) / 10
    if m.group(1):
        kw["dil"] = int(m.group(1))
    if m.group(2):
        kw["a_ref"] = int(m.group(2)) / 100
    if m.group(5):
        kw["p_train"] = int(m.group(5)) / 100
    if m.group(6):
        kw["gamma"] = int(m.group(6)) / 10
    return kw or True


def build(name):
    if name.startswith("selfzoom_"):  # scheme of SegMaR with our networks (models/selfzoom.py): selfzoom_<plug name>
        from ..models.selfzoom import as_self_zoom
        return as_self_zoom(build(name[len("selfzoom_"):]))
    if name.startswith("dual_"):  # dual_<companion>_<recipe>: decoupled PVT-x43 branch + timm companion branch
        from ..models.dual import DualPlug
        tok = name.split("_")
        rec = "_".join(t for t in tok[2:] if t not in ("daa", "sd", "sdg", "sdn", "sdgt", "sdlora", "cx4", "c3", "sdd", "sddgt", "fza", "uw", "ge") and not t.startswith(("up", "fov")))
        up = next((int(t[2:]) / 100 for t in tok if t.startswith("up")), 1.0)  # e.g. up125 -> CNN branch at 1.25x
        btok = f"{tok[1]}_cx4" if "cx4" in tok else tok[1]  # cx4: stage-4 block truncation of the CNN branch
        shared = next((t for t in ("sddgt", "sdd", "sdg", "sdn", "sdgt", "sdlora", "sd") if t in tok), None)
        return DualPlug(build(f"plug_emcad_b2_x43_{rec}"), build(f"plug_emcad_b2_{btok}_{rec}"), daa="daa" in tok,
                        up=up, shared=shared, clip3="c3" in tok, fov=_fov_kw(tok),
                        freeze_a="fza" in tok, uw="uw" in tok, ge="ge" in tok)
    if name.startswith("tri_"):  # tri_<cnnB>_<cnnC>_[cx4]_[sd]_[c3]_<recipe>: PVT-x43 + two CNN families (cx4 -> B only)
        from ..models.dual import TriPlug
        tok = name.split("_")
        rec = "_".join(t for t in tok[3:] if t not in ("sd", "cx4", "c3"))
        btok = f"{tok[1]}_cx4" if "cx4" in tok else tok[1]
        return TriPlug(build(f"plug_emcad_b2_x43_{rec}"), build(f"plug_emcad_b2_{btok}_{rec}"),
                       build(f"plug_emcad_b2_{tok[2]}_{rec}"), shared="sd" if "sd" in tok else None, clip3="c3" in tok)
    if not name.startswith(("plug_", "segv_")) and {"sa", "swa"} & set(name.split("_")):
        # baseline trained with our recipe: <baseline>[_sa][_swa] (strong augmentation / weight averaging)
        tok = name.split("_")
        m = build("_".join(t for t in tok if t not in ("sa", "swa")))
        m.sa, m.swa = "sa" in tok, "swa" in tok
        return m
    if name.startswith("plug_"):  # plug_<base>_[sw]_[sdf], e.g. plug_emcad_b0_sw_sdf: our training plug-ins on a baseline
        from ..models.plugin import PLUG, PlugIn
        tok = name.split("_")
        base_name = "_".join(tok[1:3])
        sm, fm, fc = PLUG[base_name]
        base = build(base_name)
        bb = next((TIMM_BB[t] for t in tok if t in TIMM_BB), None)
        if bb is not None:  # swap the PVT encoder for a stronger pretrained hierarchical timm backbone; rebuild the decoder
            import timm
            kw = {"out_indices": (1, 2, 3, 4)} if bb.startswith(("efficientnet", "mobilenet")) else {}  # strides 4..32
            base.net.backbone = timm.create_model(bb, pretrained=True, features_only=True, **kw)
            if "cx4" in tok and hasattr(base.net.backbone, "stages_3"):  # stage-4 truncation of the CNN (keep downsample)
                base.net.backbone.stages_3.blocks = nn.Sequential()
            if "s2k5" in tok and hasattr(base.net.backbone, "stem_0"):  # fine-RF CNN: stride-2 stem (1/2..1/16 pyramid)
                bbm = base.net.backbone                                        # + 7x7 DW kernels centre-cropped to 5x5
                bbm.stem_0.stride, bbm.stem_0.padding = (2, 2), (1, 1)
                for i in (0, 1, 2):
                    for blk in getattr(bbm, f"stages_{i}").blocks:
                        c = blk.conv_dw
                        dw = nn.Conv2d(c.in_channels, c.out_channels, 5, padding=2, groups=c.groups, bias=c.bias is not None)
                        dw.weight.data.copy_(c.weight.data[:, :, 1:6, 1:6])
                        if c.bias is not None:
                            dw.bias.data.copy_(c.bias.data)
                        blk.conv_dw = dw
            chs = base.net.backbone.feature_info.channels()[::-1]
            with repo(os.path.join(TP, "EMCAD")):
                EMCAD = importlib.import_module("lib.decoders").EMCAD
            base.net.decoder = EMCAD(channels=chs, kernel_sizes=[1, 3, 5], expansion_factor=2, dw_parallel=True, add=True,
                                     lgag_ks=3, activation="relu")
            for i, c in zip((4, 3, 2, 1), chs):
                setattr(base.net, f"out_head{i}", nn.Conv2d(c, 1, 1))
            have = dict(base.net.backbone.named_modules())  # FeatureListNet renames 'stages.0'->'stages_0'; EfficientNet doesn't
            sm = tuple("net.backbone." + (n if n in have else n.replace(".", "_"))
                       for n in base.net.backbone.feature_info.module_name()[:2])
            fc = chs[3]
        if "s2k5" in tok:  # stride-2 pyramid: resize every head output to the input size (not fixed x32..x4 factors)
            _n = base.net

            def _fwd_s2(x, mode="test", _n=_n):
                x1, x2, x3, x4 = _n.backbone(x)
                ds = _n.decoder(x4, [x3, x2, x1])
                return [F.interpolate(getattr(_n, f"out_head{i}")(d), size=x.shape[-2:], mode="bilinear")
                        for i, d in zip((4, 3, 2, 1), ds)]
            base.net.forward = _fwd_s2
        if "h2" in tok:  # half-resolution model: area-downsampled input, outputs upsampled back to the input size
            _fw = base.net.forward

            def _half(x, mode="test", _fw=_fw):
                hs = [-(-d // 64) * 32 for d in x.shape[-2:]]  # half size, rounded up to a multiple of 32 (352 -> 192)
                outs = _fw(F.interpolate(x, size=hs, mode="area"))
                return [F.interpolate(o, size=x.shape[-2:], mode="bilinear", align_corners=False) for o in outs]
            base.net.forward = _half
        if "x43" in tok:  # same stage-4 truncation as our model (decoder diagnostic)
            for _ in range(3):
                del base.net.backbone.block4[-1]
        if {"stk", "amp", "hr", "hr2", "unc", "lcn", "illum", "rtx", "spc", "lds", "scn", "s16", "dwt", "hyb", "hybn", "hybp", "hybf", "iq", "hybd", "hybdp"} & set(tok):  # candidate architectural blocks (models/emx_blocks.py)
            from ..models.emx_blocks import install
            install(base.net, tok)
        m = PlugIn(base, sm, fm, fc, sw="sw" in tok, sdf="sdf" in tok, ctr="ctr" in tok)
        if {"hyb", "hybn", "hybp", "hybf", "hybd", "hybdp"} & set(tok):  # same feature-style perturbation on the companion's early stages
            for st in (base.net.cnn.stages_0, base.net.cnn.stages_1):
                st.register_forward_hook(m._style_hook)
        if "hr2" in tok:  # the 1/2-res image stem gets the same feature-style perturbation as the encoder
            base.net.hr.stem.register_forward_hook(m._style_hook)
        if "s2k5" in tok:  # 1/2-res CNN pyramid: timm grad checkpointing on the stages while training only (VRAM)
            _st = [mod for n, mod in base.net.backbone.named_modules()
                   if n.split(".")[-1].startswith("stages_") and hasattr(mod, "grad_checkpointing")]

            def _train(mode=True, _tr=m.train, _st=_st):
                for st in _st:
                    st.grad_checkpointing = mode
                return _tr(mode)
            m.train = _train
        m.zo = 0.5 if ("zo" in tok or "zo3" in tok) else 0.0  # scale-shift paste (data.dataset._scale_shift)
        m.zo_ver = 3 if "zo3" in tok else 1
        m.sa = "sa" in tok  # strong augmentation (data.dataset.train_aug)
        m.swa = "swa" in tok  # weight averaging over the second half of training (engine.trainer.fit)
        if "kd" in tok:
            m.kd_runs = [f"runs/A/plug_emcad_b2_sw_sdf_sa_swa/seed{s}" for s in range(3)]
            m.kd_weight = 1.0
        return m
    if name.startswith("segv_"):  # our model: segv_<b0|b1|b2>[_rvh][_sw][_sdf][_rce]
        from ..models.segverify import SegVerify
        tok = name.split("_")
        m = SegVerify(enc=tok[1], rvh="rvh" in tok, sw="sw" in tok, sdf="sdf" in tok,
                      rce="rce" in tok, nw="nw" in tok, e=6 if "e6" in tok else 4 if "e4" in tok else 2 if "e2" in tok else 1,
                      ep="ep" in tok, ct="ct" in tok, pr="pr" in tok, dx="dx" in tok, el="el" in tok, sc="sc" in tok, t1="t1" in tok, st="st" in tok, h4="h4" in tok, ip="ip" in tok, x4=2 if "x42" in tok else 3 if "x43" in tok else int("x4" in tok), ns="ns" in tok, mh=3 if ("mh" in tok or "mh2" in tok) else 0, mh2="mh2" in tok, mt=2 if "mt2" in tok else int("mt" in tok or "mtp" in tok), sar=3 if "sar3" in tok else 2 if "sar" in tok else 0, at="at" in tok, lg="lg" in tok, weights_dir=W)
        m.zo = 0.5 if ("zo" in tok or "zo3" in tok) else 0.0  # scale-shift paste (data.dataset._scale_shift)
        m.zo_ver = 3 if "zo3" in tok else 1
        m.swa = "swa" in tok
        m.sa = "sa" in tok
        m.zo_add = 0.3 if "za" in tok else 0.0  # dual-lesion frames (second, shrunken lesion added)
        if tok[1].startswith("dv2") and "fzb" in tok:  # frozen foundation encoder
            m.backbone.requires_grad_(False)
        if tok[1].startswith("dv2") and "ft4" in tok:  # train only the last 4 ViT blocks
            m.backbone.requires_grad_(False)
            for b in m.backbone.blocks[8:]:
                b.requires_grad_(True)
            m.backbone.norm.requires_grad_(True)
        if "cf" in tok:
            m.cf_weight = 1.0
        if "fz1" in tok:  # probe: keep ImageNet stage-1 weights frozen
            for mod in (m.backbone.patch_embed1, m.backbone.block1, m.backbone.norm1):
                mod.requires_grad_(False)
        if "mtp" in tok and getattr(m, "style", None) is not None:
            m.style.pair = True  # mirror-twin with paired style noise
        if "kd" in tok:  # distil from the 3-seed EMCAD-B2 plug-in ensemble (strong aug + swa recipe)
            m.kd_runs = [f"runs/A/plug_emcad_b2_sw_sdf_sa_swa/seed{s}" for s in range(3)]
            m.kd_weight = 1.0
        return m
    if name == "unet":
        from .unets import UNet
        return Wrapped(UNet(64))
    if name == "unetpp":
        from .unets import UNetPP
        return Wrapped(UNetPP(32))
    if name == "pranet":
        with repo(os.path.join(TP, "PraNet")):
            mod = importlib.import_module("lib.PraNet_Res2Net")
            r2n = importlib.import_module("lib.Res2Net_v1b")

            def _res2net(pretrained=False, **kw):  # official code hard-codes an absolute weight path
                net = r2n.Res2Net(r2n.Bottle2neck, [3, 4, 6, 3], baseWidth=26, scale=4, **kw)
                net.load_state_dict(torch.load(os.path.join(W, "res2net50_v1b_26w_4s-3cf99910.pth"), map_location="cpu"))
                return net

            mod.res2net50_v1b_26w_4s = _res2net
            m = mod.PraNet()
        return Wrapped(m, pred_index=3)  # lateral_map_2 (finest), as in MyTest.py
    if name == "polyp_pvt":
        with repo(os.path.join(TP, "Polyp-PVT")):
            m = importlib.import_module("lib.pvt").PolypPVT()
        return Wrapped(m, pred_index="sum")  # P1 + P2, as in Test.py
    if name == "pvt_cascade":
        with repo(os.path.join(TP, "CASCADE")):
            m = importlib.import_module("lib.networks").PVT_CASCADE()
        return Wrapped(m, pred_index="sum")  # p1+p2+p3+p4, as in test_polyp.py
    if name in ("emcad_b0", "emcad_b2"):
        with repo(os.path.join(TP, "EMCAD")):
            enc = "pvt_v2_b0" if name.endswith("b0") else "pvt_v2_b2"
            m = importlib.import_module("lib.networks").EMCADNet(num_classes=1, encoder=enc, pretrain=True,
                                                                  pretrained_dir="./pretrained_pth/pvt/")
        return Wrapped(m, pred_index=-1)  # last output (p1), as in test_polyp.py
    if name == "meganet":
        with repo(os.path.join(TP, "MEGANet/MEGANet-ResNet")):
            m = importlib.import_module("lib.EGANet").EGANetModel()
        return Wrapped(m, pred_index=0)  # out1, as in test.py
    if name == "cfanet":
        with repo(os.path.join(TP, "CFANet")):
            m = importlib.import_module("lib.model").CFANet(channel=64)
        # The released CFA-Net code never loads ImageNet weights (Res2Net_model uses pretrained=False); restore them.
        sd = torch.load(os.path.join(W, "res2net50_v1b_26w_4s-3cf99910.pth"), map_location="cpu")
        missing, unexpected = m.resnet.load_state_dict(sd, strict=False)
        assert not missing and set(unexpected) <= {"fc.weight", "fc.bias"}, (missing, unexpected)
        return Wrapped(m, pred_index=3, edge_index=0)  # (edge, s1, s2, s3); s3 at test
    if name == "segformer_b0":
        from transformers import SegformerForSemanticSegmentation
        m = SegformerForSemanticSegmentation.from_pretrained(os.path.join(W, "mit-b0"), num_labels=1,
                                                             ignore_mismatched_sizes=True)
        return Wrapped(m)
    raise KeyError(name)


TIMM_BB = {"tvit": "tiny_vit_21m_224.dist_in22k_ft_in1k", "cnxn": "convnext_nano.in12k_ft_in1k",
           "cnxf": "convnext_femto.d1_in1k", "cnxa": "convnext_atto.d2_in1k", "cnxp": "convnext_pico.d1_in1k",
           "c2a": "convnextv2_atto.fcmae_ft_in1k", "effb0": "efficientnet_b0.ra_in1k"}


def check_pretrained(model, name):
    """Sanity check: a backbone tensor equals the pretrained file (guards silent `k in model_dict` filters)."""
    if name.startswith("tri_"):
        tok = name.split("_")
        rec = "_".join(t for t in tok[3:] if t not in ("sd", "cx4", "c3"))
        return (check_pretrained(model.a, f"plug_emcad_b2_x43_{rec}") and check_pretrained(model.b, f"plug_emcad_b2_{tok[1]}_{rec}")
                and check_pretrained(model.c, f"plug_emcad_b2_{tok[2]}_{rec}"))
    if name.startswith("dual_"):
        tok = name.split("_")
        rec = "_".join(t for t in tok[2:] if t not in ("daa", "sd", "sdg", "sdn", "sdgt", "sdlora", "cx4", "c3", "sdd", "sddgt", "fza", "uw") and not t.startswith(("up", "fov")))
        return check_pretrained(model.a, f"plug_emcad_b2_x43_{rec}") and check_pretrained(model.b, f"plug_emcad_b2_{tok[1]}_{rec}")
    files = {"polyp_pvt": "pvt_v2_b2.pth", "pvt_cascade": "pvt_v2_b2.pth", "emcad_b2": "pvt_v2_b2.pth",
             "emcad_b0": "pvt_v2_b0.pth", "pranet": "res2net50_v1b_26w_4s-3cf99910.pth",
             "cfanet": "res2net50_v1b_26w_4s-3cf99910.pth"}
    if name.startswith("plug_"):
        bb = next((TIMM_BB[t] for t in name.split("_") if t in TIMM_BB), None)
        if bb is not None:
            import timm
            ref = next(iter(timm.create_model(bb, pretrained=True, features_only=True).state_dict().items()))
            bbm = model.base.net.backbone
            got = getattr(bbm, "bb", bbm).state_dict()[ref[0]]  # unwrap AdaptedBackbone (shared decoder)
            assert torch.equal(got.cpu(), ref[1]), f"{name}: timm backbone weights not loaded"
            return True
        name = "_".join(name.split("_")[1:3])
    if name.startswith("segv_dv2"):  # timm DINOv2: check a weight against the cached pretrained model
        import timm
        ref = timm.create_model("vit_small_patch14_reg4_dinov2.lvd142m", pretrained=True).patch_embed.proj.weight
        assert torch.equal(model.backbone.patch_embed.proj.weight.detach().cpu(), ref), f"{name}: DINOv2 weights not loaded"
        return True
    if name.startswith("segv_"):
        files[name] = f"pvt_v2_{name.split('_')[1]}.pth"
    if name not in files:
        return True
    ref = torch.load(os.path.join(W, files[name]), map_location="cpu")
    key = "patch_embed1.proj.weight" if "pvt" in files[name] else "conv1.0.weight"
    hits = [t for k, t in model.state_dict().items() if k.endswith(key)]
    ok = any(t.shape == ref[key].shape and torch.equal(t.cpu(), ref[key]) for t in hits)
    assert ok, f"{name}: pretrained backbone weights not loaded"
    return ok


BASELINES = ["unet", "unetpp", "pranet", "polyp_pvt", "pvt_cascade", "emcad_b0", "emcad_b2", "meganet", "cfanet",
             "segformer_b0"]
