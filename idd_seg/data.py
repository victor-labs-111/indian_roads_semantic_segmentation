"""Splits for the 480-px subset (see tools/make_subset.py).

Layout: <root>/leftImg8bit/{train,val}/<drive>/<id>_leftImg8bit.jpg
        <root>/gtFine/{train,val}/<drive>/<id>_gtFine_labellevel3Ids.png
"""
import csv
import hashlib
from pathlib import Path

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
