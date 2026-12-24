"""Split-file driven polyp dataset. Paths in split JSONs are relative to the data root."""
import json
import math
import os

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def load_split(split_file):
    with open(split_file) as f:
        return json.load(f)


def train_aug(seed=None, strong=False):
    if strong:  # wider zoom (changes the lesion's share of the frame) + scanner-like photometric/optical changes
        return A.Compose([
            A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5),
            A.Affine(rotate=(-30, 30), scale=(0.6, 1.4), translate_percent=(-0.1, 0.1), border_mode=cv2.BORDER_CONSTANT,
                     fill=0, fill_mask=0, p=0.7),
            A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.08, p=0.7),
            A.RandomGamma(gamma_limit=(70, 150), p=0.3),
            A.OneOf([A.GaussianBlur(blur_limit=(3, 7)), A.MotionBlur(blur_limit=(3, 7))], p=0.3),
            A.ImageCompression(quality_range=(40, 95), p=0.3),
        ], seed=seed)
    return A.Compose([
        A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5),
        A.Affine(rotate=(-15, 15), scale=(0.9, 1.1), p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.5),
    ], seed=seed)


class PolypDataset(Dataset):
    """Returns image (3,S,S) normalised, mask (1,S,S) in {0,1}; in eval mode also the full-res mask + name."""

    def __init__(self, pairs, root, size=352, train=False, neg_p=0.0, min_side=0.35, zo=0.0, zo_area=(0.002, 0.03),
                 zo_ver=1, strong_aug=False, zo_add=0.0):
        self.zo_add = zo_add  # prob. of adding a second, shrunken lesion to the frame (multi-lesion frames)
        self.pairs, self.root, self.size, self.train = pairs, root, size, train
        self.aug = train_aug(strong=strong_aug) if train else None
        self.neg_p, self.min_side = neg_p, min_side
        self.zo, self.zo_area, self.zo_ver = zo, zo_area, zo_ver  # scale-shift paste: prob. and target lesion-area range (fraction of frame)
        self.free = {}  # i -> list of polyp-free strips (x0, y0, x1, y1), filled lazily

    def _free_strips(self, mask):
        """Axis-aligned strips of the frame that do not touch the polyp bounding box (source-only empty frames)."""
        H, W = mask.shape
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return [(0, 0, W, H)]
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        m = int(0.02 * max(H, W))  # small margin around the polyp box
        strips = [(0, 0, max(x0 - m, 0), H), (min(x1 + m, W), 0, W, H), (0, 0, W, max(y0 - m, 0)), (0, min(y1 + m, H), W, H)]
        side = self.min_side * min(H, W)
        return [s for s in strips if min(s[2] - s[0], s[3] - s[1]) >= side]

    def _neg_crop(self, i, img, mask):
        if i not in self.free:
            self.free[i] = self._free_strips(mask)
        if not self.free[i]:
            return None
        x0, y0, x1, y1 = self.free[i][np.random.randint(len(self.free[i]))]
        s = min(x1 - x0, y1 - y0)
        cx, cy = x0 + np.random.randint(x1 - x0 - s + 1), y0 + np.random.randint(y1 - y0 - s + 1)
        return img[cy:cy + s, cx:cx + s], np.zeros((s, s), np.uint8)

    def _scale_shift(self, i, img, mask, img_s, mask_s, add=False):
        """Scale-shift paste: a square crop around the lesion (2-3x its box) is shrunk so the lesion covers a
        log-uniform area fraction in zo_area and feather-blended onto a polyp-free crop of the same frame. Produces
        the small-lesion-on-mucosa frames that dominate misses at unseen centres. Returns None if not applicable."""
        S = self.size
        ys, xs = np.nonzero(mask_s)
        a0 = mask_s.mean()
        if len(xs) == 0:
            return None
        at = math.exp(np.random.uniform(math.log(self.zo_area[0]), math.log(self.zo_area[1])))
        if at >= a0:
            return None
        if add:  # dual-lesion frame: the shrunken copy is ADDED to the original frame, away from the lesion
            bg = img_s
        else:
            bg = self._neg_crop(i, img, mask)
            if bg is None:
                return None
            bg = cv2.resize(bg[0], (S, S), interpolation=cv2.INTER_LINEAR)
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        side = int(min(S, max(xs.max() - xs.min(), ys.max() - ys.min()) * np.random.uniform(2.0, 3.0)))
        x0 = int(np.clip(cx - side / 2, 0, S - side)); y0 = int(np.clip(cy - side / 2, 0, S - side))
        pi, pm = img_s[y0:y0 + side, x0:x0 + side], mask_s[y0:y0 + side, x0:x0 + side]
        n = max(8, int(round(side * math.sqrt(at / a0))))
        pi = cv2.resize(pi, (n, n), interpolation=cv2.INTER_AREA)
        if self.zo_ver == 1:
            # v1: radial feather centred on the crop; label = lesion pixels with blend weight >= 0.5 (visible lesion)
            pm = cv2.resize(pm, (n, n), interpolation=cv2.INTER_NEAREST)
            u = (np.arange(n) + 0.5) / n - 0.5
            d = np.sqrt(u[:, None] ** 2 + u[None, :] ** 2)  # opaque inside 0.3, transparent from 0.5
            al = np.clip((0.5 - d) / 0.2, 0, 1) * (pi.max(-1) >= 20)  # black frame border stays transparent
            al = cv2.GaussianBlur(al.astype(np.float32), (0, 0), max(0.5, 0.02 * n))[..., None]
        else:
            # v3: feather centred on the LESION, opaque up to its radius (+15%), so the whole lesion is visible
            pm = (cv2.resize(pm.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA) >= 0.5).astype(np.uint8)
            yy, xx = np.nonzero(pm)
            if len(xx) == 0:
                return None
            gy, gx = np.mgrid[0:n, 0:n].astype(np.float32)
            d = np.sqrt((gx - xx.mean()) ** 2 + (gy - yy.mean()) ** 2)
            r_in = 1.15 * d[pm > 0].max() + 1.0
            r_out = max(r_in + 0.25 * n, min(gx.max() - xx.mean(), xx.mean(), gy.max() - yy.mean(), yy.mean(), n / 2))
            nb = pi.max(-1) >= 20  # black frame border stays transparent
            al = np.clip((r_out - d) / (r_out - r_in), 0, 1) * nb
            al = np.maximum(cv2.GaussianBlur(al.astype(np.float32), (0, 0), max(0.5, 0.02 * n)), (d <= r_in) * nb)[..., None]
        px, py = np.random.randint(S - n + 1), np.random.randint(S - n + 1)
        if add:
            free = cv2.dilate(mask_s, np.ones((15, 15), np.uint8)) == 0
            for _ in range(20):
                if free[py:py + n, px:px + n].all() and bg[py + n // 2, px + n // 2].max() >= 20:
                    break
                px, py = np.random.randint(S - n + 1), np.random.randint(S - n + 1)
            else:
                return None
        out, om = bg.copy(), (mask_s.copy() if add else np.zeros_like(mask_s))
        out[py:py + n, px:px + n] = (al * pi + (1 - al) * out[py:py + n, px:px + n]).astype(np.uint8)
        om[py:py + n, px:px + n] = np.maximum(om[py:py + n, px:px + n], pm * (al[..., 0] >= 0.5))
        return out, om

    def __len__(self):
        return len(self.pairs)

    def _read(self, i):
        ip, mp = self.pairs[i]
        img = cv2.cvtColor(cv2.imread(os.path.join(self.root, ip), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        mask = (cv2.imread(os.path.join(self.root, mp), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        if mask.shape != img.shape[:2]:
            mask = cv2.resize(mask, img.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        return img, mask, ip

    def __getitem__(self, i):
        img, mask, name = self._read(i)
        if self.train and self.neg_p > 0 and np.random.rand() < self.neg_p:  # polyp-free crop as an empty frame
            c = self._neg_crop(i, img, mask)
            if c is not None:
                img, mask = c
        full_mask = mask
        img_s = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        mask_s = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        if self.train and self.zo > 0 and mask_s.any() and np.random.rand() < self.zo:
            o = self._scale_shift(i, img, mask, img_s, mask_s)
            if o is not None:
                img_s, mask_s = o
        elif self.train and self.zo_add > 0 and mask_s.any() and np.random.rand() < self.zo_add:
            o = self._scale_shift(i, img, mask, img_s, mask_s, add=True)
            if o is not None:
                img_s, mask_s = o
        if self.aug is not None:
            o = self.aug(image=img_s, mask=mask_s)
            img_s, mask_s = o["image"], o["mask"]
        x = (img_s.astype(np.float32) / 255.0 - MEAN) / STD
        x = torch.from_numpy(x.transpose(2, 0, 1).astype(np.float32))
        y = torch.from_numpy(mask_s[None].astype(np.float32))
        if self.train:
            return x, y
        return x, y, torch.from_numpy(full_mask), name


def eval_collate(batch):
    """Eval batches keep variable-size full-res masks as a list."""
    xs, ys, fulls, names = zip(*batch)
    return torch.stack(xs), torch.stack(ys), list(fulls), list(names)
