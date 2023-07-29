"""Image/mask pairs from the 480-px subset (see tools/make_subset.py).

Layout: <root>/leftImg8bit/{train,val}/<drive>/<id>_leftImg8bit.jpg
        <root>/gtFine/{train,val}/<drive>/<id>_gtFine_labellevel3Ids.png
"""
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
HOLDOUT_SALT = "idd-seg-holdout-v1"
HOLDOUT_DRIVES = 18          # of the 120 official train drives (15 %)


def scan(root, split):
    """all (split, drive, img_id) with both files present, sorted"""
    root = Path(root)
    out = []
    for m in sorted((root / "gtFine" / split).glob("*/*_gtFine_labellevel3Ids.png")):
        img_id = m.name.replace("_gtFine_labellevel3Ids.png", "")
        if (root / "leftImg8bit" / split / m.parent.name / f"{img_id}_leftImg8bit.jpg").exists():
            out.append((split, m.parent.name, img_id))
    return out


def holdout_drives(train_drives):
    """drive-level internal holdout: the HOLDOUT_DRIVES train drives with the
    smallest salted hash. Independent of image content and of results."""
    key = lambda d: hashlib.sha256(f"{HOLDOUT_SALT}:{d}".encode()).hexdigest()
    return sorted(sorted(set(train_drives), key=key)[:HOLDOUT_DRIVES], key=int)


def read_split(path):
    with open(path) as f:
        return [(r["split"], r["drive"], r["img_id"]) for r in csv.DictReader(f)]


def write_split(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "drive", "img_id"])
        w.writerows(rows)


def paths(root, item):
    split, drive, img_id = item
    root = Path(root)
    return (root / "leftImg8bit" / split / drive / f"{img_id}_leftImg8bit.jpg",
            root / "gtFine" / split / drive / f"{img_id}_gtFine_labellevel3Ids.png")


class IDDSeg(torch.utils.data.Dataset):
    """train=True: random crop (crop_hw) + horizontal flip. scale < 1 shrinks
    image (bilinear) and mask (nearest) first. train=False: whole image."""

    def __init__(self, root, items, train=False, crop_hw=(224, 448), scale=1.0, seed=0):
        self.root, self.items, self.train = root, items, train
        self.crop_hw, self.scale = crop_hw, scale
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.items)

    def load(self, i):
        ip, mp = paths(self.root, self.items[i])
        img, mask = Image.open(ip).convert("RGB"), Image.open(mp)
        if self.scale != 1.0:
            size = (round(img.width * self.scale), round(img.height * self.scale))
            img, mask = img.resize(size, Image.BILINEAR), mask.resize(size, Image.NEAREST)
        return np.asarray(img), np.asarray(mask)

    def __getitem__(self, i):
        img, mask = self.load(i)
        if self.train:
            ch, cw = self.crop_hw
            h, w = mask.shape
            y = self.rng.integers(0, h - ch + 1)
            x = self.rng.integers(0, w - cw + 1)
            img, mask = img[y:y + ch, x:x + cw], mask[y:y + ch, x:x + cw]
            if self.rng.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
        x = (img.astype(np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), torch.from_numpy(mask.astype(np.int64).copy())
