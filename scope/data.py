"""COD datasets in the standard SINet-V2 / PraNet layout.

data_root/
  TrainDataset/Imgs, TrainDataset/GT            (CAMO-train + COD10K-train, 4040 images)
  TrainDataset/NegImgs                           (optional; background / non-camouflaged images)
  TestDataset/{CAMO,COD10K,NC4K,CHAMELEON}/Imgs, GT
"""
from __future__ import annotations

import os
import random
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
EXT = (".jpg", ".jpeg", ".png", ".bmp")


def _list(d: str) -> List[str]:
    return sorted(f for f in os.listdir(d) if f.lower().endswith(EXT))


def _read_img(p):
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def _stem_map(d):
    return {os.path.splitext(f)[0]: os.path.join(d, f) for f in _list(d)}


class CODTrain(Dataset):
    def __init__(self, root: str, size: int = 512, use_negatives: bool = False, neg_ratio: float = 0.15):
        img_dir, gt_dir = os.path.join(root, "Imgs"), os.path.join(root, "GT")
        gts = _stem_map(gt_dir)
        self.pos: List[Tuple[str, str]] = [(os.path.join(img_dir, f), gts[os.path.splitext(f)[0]])
                                           for f in _list(img_dir) if os.path.splitext(f)[0] in gts]
        self.neg: List[str] = []
        nd = os.path.join(root, "NegImgs")
        if use_negatives and os.path.isdir(nd):
            self.neg = [os.path.join(nd, f) for f in _list(nd)]
        self.n_neg = int(len(self.pos) * neg_ratio) if self.neg else 0
        self.size = size
        assert self.pos, f"no training pairs found in {root}"

    def __len__(self):
        return len(self.pos) + self.n_neg

    def _aug(self, img, msk):
        s = self.size
        h, w = img.shape[:2]
        # random scale-crop (keeps aspect distortion mild)
        sc = random.uniform(0.6, 1.0)
        ch, cw = int(h * sc), int(w * sc)
        y0, x0 = random.randint(0, h - ch), random.randint(0, w - cw)
        img, msk = img[y0:y0 + ch, x0:x0 + cw], msk[y0:y0 + ch, x0:x0 + cw]
        img = cv2.resize(img, (s, s), interpolation=cv2.INTER_LINEAR)
        msk = cv2.resize(msk, (s, s), interpolation=cv2.INTER_LINEAR)
        if random.random() < 0.5:
            img, msk = img[:, ::-1], msk[:, ::-1]
        if random.random() < 0.2:
            img, msk = img[::-1], msk[::-1]
        img = img.astype(np.float32) / 255.0
        # photometric jitter (mild: camouflage cues are subtle, avoid destroying them)
        img = img * random.uniform(0.85, 1.15) + random.uniform(-0.06, 0.06)
        g = img.mean(-1, keepdims=True)
        img = g + (img - g) * random.uniform(0.8, 1.2)
        return np.clip(img, 0, 1), msk

    def __getitem__(self, i):
        if i < len(self.pos):
            ip, gp = self.pos[i]
            img = _read_img(ip)
            msk = cv2.imread(gp, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            has = 1.0
        else:
            img = _read_img(random.choice(self.neg))
            msk = np.zeros(img.shape[:2], np.float32)
            has = 0.0
        img, msk = self._aug(img, msk)
        img = (img - MEAN) / STD
        return (torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))),
                torch.from_numpy(np.ascontiguousarray((msk > 0.5).astype(np.float32)))[None],
                torch.tensor(has))


class CODTest(Dataset):
    def __init__(self, root: str, size: int = 512):
        self.img_dir, self.gt_dir = os.path.join(root, "Imgs"), os.path.join(root, "GT")
        self.files = _list(self.img_dir)
        self.size = size

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]
        img = _read_img(os.path.join(self.img_dir, f))
        stem = os.path.splitext(f)[0]
        gp = next((os.path.join(self.gt_dir, stem + e) for e in (".png", ".jpg", ".bmp")
                   if os.path.exists(os.path.join(self.gt_dir, stem + e))), None)
        gt = cv2.imread(gp, cv2.IMREAD_GRAYSCALE) if gp else np.zeros(img.shape[:2], np.uint8)
        h, w = img.shape[:2]
        x = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = (x - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), torch.from_numpy(gt.copy()), stem, (h, w)
