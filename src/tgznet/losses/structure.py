"""Structure loss (weighted BCE + weighted IoU), the standard polyp-segmentation objective (PraNet, Polyp-PVT)."""
import torch
import torch.nn.functional as F


def structure_loss(logit, mask, reduce=True):
    if logit.shape[-2:] != mask.shape[-2:]:
        logit = F.interpolate(logit, size=mask.shape[-2:], mode="bilinear", align_corners=False)
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(logit, mask, reduction="none")
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))
    pred = torch.sigmoid(logit)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (wbce + wiou).mean() if reduce else (wbce + wiou)


def edge_from_mask(mask, k=3):
    """Morphological-gradient boundary map (for edge-supervised baselines such as CFA-Net)."""
    pad = k // 2
    dil = F.max_pool2d(mask, k, 1, pad)
    ero = -F.max_pool2d(-mask, k, 1, pad)
    return (dil - ero).clamp(0, 1)
