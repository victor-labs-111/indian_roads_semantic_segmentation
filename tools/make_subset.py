"""Make the 480-px IDD segmentation subset (train + val) used in this repo.

Needs the official IDD Segmentation download (login + licence at idd.insaan.iiit.ac.in),
`pip install numpy pillow tqdm`, and the AutoNUE code at commit 5d9a93b:

    git clone https://github.com/AutoNUE/public-code
    git -C public-code checkout 5d9a93beb176b03dd32c79ce050d0fbddc9acd00

    python tools/make_subset.py --idd /path/to/IDD_Segmentation --autonue public-code \
        --out data/idd_subset [--archive /path/to/downloaded/file]

--idd = the folder with leftImg8bit/ and gtFine/. --archive (optional) records size and sha256
of the download.

Per labelled image of train and val:
- mask: gtFine/{split}/{drive}/{id}_gtFine_polygons.json rasterised with the official AutoNUE
  function at full resolution, level3Id encoding (26 trainable classes, 255 = ignore)
- mask resized to width 480 with NEAREST (no new ids), image with BILINEAR, aspect ratio kept
- JPEG (quality 92) images, PNG masks, same {split}/{drive}/ folders
- manifest.csv: original size, sha256 of original image and json and of the outputs, ids and
  pixel counts per id before and after the resize
The test split is skipped (no public labels).
"""
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import PIL

WIDTH = 480


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idd", required=True)
    ap.add_argument("--autonue", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--archive", action="append", default=[])
    a = ap.parse_args()
    idd, out, code = Path(a.idd), Path(a.out), Path(a.autonue)
    assert (idd / "leftImg8bit").is_dir() and (idd / "gtFine").is_dir(), "--idd must contain leftImg8bit/ and gtFine/"
    # The AutoNUE code checks `from PIL import PILLOW_VERSION`, which Pillow removed in 9.0.
    # Setting the attribute lets it import on new Pillow; nothing else in its code is changed.
    shim = not hasattr(PIL, "PILLOW_VERSION")
    if shim:
        PIL.PILLOW_VERSION = PIL.__version__
    sys.path.insert(0, str(code / "helpers"))
    sys.path.insert(0, str(code / "preperation"))
    from annotation import Annotation            # noqa: E402  (official AutoNUE code)
    from json2labelImg import createLabelImage   # noqa: E402
    import anue_labels                            # noqa: E402

    out.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    rows, problems = [], []
    splits_found = sorted(p.name for p in (idd / "gtFine").iterdir() if p.is_dir())
    for split in ["train", "val"]:
        jsons = sorted((idd / "gtFine" / split).glob("*/*_gtFine_polygons.json"))
        print(split, len(jsons), "annotated images", flush=True)
        for i, js in enumerate(jsons):
            drive = js.parent.name
            img_id = js.name.replace("_gtFine_polygons.json", "")
            cands = sorted((idd / "leftImg8bit" / split / drive).glob(img_id + "_leftImg8bit.*"))
            if len(cands) != 1:
                problems.append({"split": split, "drive": drive, "img_id": img_id, "problem": f"{len(cands)} image files"})
                continue
            img_path = cands[0]
            ann = Annotation()
            ann.fromJsonFile(str(js))
            mask = createLabelImage(str(js), ann, "level3Id")
            img = Image.open(img_path).convert("RGB")
            if img.size != mask.size:
                problems.append({"split": split, "drive": drive, "img_id": img_id, "problem": f"image {img.size} vs json {mask.size}"})
                continue
            w, h = img.size
            nh = round(h * WIDTH / w)
            m_small = mask.resize((WIDTH, nh), Image.NEAREST)
            i_small = img.resize((WIDTH, nh), Image.BILINEAR)
            od = out / "leftImg8bit" / split / drive
            md = out / "gtFine" / split / drive
            od.mkdir(parents=True, exist_ok=True)
            md.mkdir(parents=True, exist_ok=True)
            op = od / f"{img_id}_leftImg8bit.jpg"
            mp = md / f"{img_id}_gtFine_labellevel3Ids.png"
            i_small.save(op, quality=92)
            m_small.save(mp)
            full = np.asarray(mask)
            small = np.asarray(m_small)
            ids_full, cnt_full = np.unique(full, return_counts=True)
            ids_small, cnt_small = np.unique(small, return_counts=True)
            rows.append({
                "split": split, "drive": drive, "img_id": img_id,
                "orig_file": img_path.name, "orig_w": w, "orig_h": h, "out_w": WIDTH, "out_h": nh,
                "sha256_orig_image": sha256(img_path), "sha256_json": sha256(js),
                "sha256_out_image": sha256(op), "sha256_out_mask": sha256(mp),
                "ids_full": " ".join(map(str, ids_full)), "ids_small": " ".join(map(str, ids_small)),
                "counts_full": json.dumps(dict(zip(map(int, ids_full), map(int, cnt_full)))),
                "counts_small": json.dumps(dict(zip(map(int, ids_small), map(int, cnt_small)))),
                "new_ids_after_resize": " ".join(map(str, sorted(set(ids_small) - set(ids_full)))),
            })
            if (i + 1) % 250 == 0:
                print(f"  {i + 1}/{len(jsons)}  {time.time() - t0:.0f} s", flush=True)

    with open(out / "manifest.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    if problems:
        with open(out / "problems.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(problems[0]))
            wr.writeheader()
            wr.writerows(problems)
    archives = [{"file": Path(p).name, "bytes": Path(p).stat().st_size, "sha256": sha256(p)} for p in a.archive]
    labels_src = Path(anue_labels.__file__)
    info = {
        "script": "make_idd_subset.py", "width": WIDTH, "encoding": "level3Id",
        "pillow_version_shim": shim, "mask_resize": "PIL NEAREST", "image_resize": "PIL BILINEAR", "jpeg_quality": 92,
        "splits_found_in_gtFine": splits_found, "splits_written": ["train", "val"],
        "images_written": len(rows), "problems": len(problems),
        "images_with_new_ids_after_resize": sum(1 for r in rows if r["new_ids_after_resize"]),
        "archives": archives,
        "autonue_anue_labels_sha256": sha256(labels_src),
        "python": platform.python_version(), "pillow": PIL.__version__, "numpy": np.__version__,
        "platform": platform.platform(), "seconds": round(time.time() - t0),
        "finished_local_time": time.strftime("%Y-%m-%d %H:%M:%S %z"),
    }
    (out / "subset_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))

    zpath = out.with_suffix(".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(out.parent))
    print("wrote", zpath, round(zpath.stat().st_size / 1e6), "MB")


if __name__ == "__main__":
    main()
