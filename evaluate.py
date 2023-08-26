"""Evaluate a checkpoint on a split: per-class IoU with support, mean IoU, pixel accuracy,
per-drive results and results by frame shape. Ignored pixels (255) are excluded first;
classes with zero union are NaN and left out of means.

python evaluate.py runs/main/best.pt --split holdout     (or val)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from idd_seg import classes, data, metrics
from idd_seg.model import LRASPP
from train import evaluate


def summarise(cm):
    pc = metrics.per_class(cm)
    return {"miou": metrics.mean_iou(cm), "miou_road_users": metrics.mean_iou(cm, classes.ROAD_USERS),
            "pixel_acc": metrics.pixel_accuracy(cm), "pixels": int(cm.sum()),
            "zero_union_classes": [classes.NAMES[i] for i in np.where(np.isnan(pc["iou"]))[0]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--split", default="holdout", choices=["val", "holdout"])
    ap.add_argument("--data", default="data/idd_subset")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(2)
    ck = torch.load(a.ckpt)
    model = LRASPP(classes.N_CLASSES)
    model.load_state_dict(ck["model"])
    items = data.read_split(f"splits/{a.split}.csv")
    out = Path(a.out or Path("results") / Path(a.ckpt).parent.name)
    out.mkdir(parents=True, exist_ok=True)

    per_img = []
    total = np.zeros((classes.N_CLASSES,) * 2, dtype=np.int64)
    for it in items:
        ds = data.IDDSeg(a.data, [it])
        cm = evaluate(model, ds, scale=a.scale)
        total += cm
        per_img.append((it, cm, ds[0][1].shape[0]))

    pc = metrics.per_class(total)
    tab = pd.DataFrame({"class_id": range(classes.N_CLASSES), "name": classes.NAMES,
                        "road_user": [i in classes.ROAD_USERS for i in range(classes.N_CLASSES)],
                        "support_pixels": pc["support"], "tp": pc["tp"].astype(int), "fp": pc["fp"].astype(int),
                        "fn": pc["fn"].astype(int), "iou": pc["iou"].round(4)})
    tab.to_csv(out / f"{a.split}_per_class.csv", index=False)
    pd.DataFrame(total, index=classes.NAMES, columns=classes.NAMES).to_csv(out / f"{a.split}_confusion.csv")

    rows = []
    for key, sel in [("drive", lambda it, h: it[1]), ("frame_height_px", lambda it, h: h)]:
        groups = {}
        for it, cm, h in per_img:
            g = sel(it, h)
            groups.setdefault(g, [0, np.zeros_like(total)])
            groups[g][0] += 1
            groups[g][1] += cm
        for g, (n, cm) in groups.items():
            s = summarise(cm)
            rows.append({"group_by": key, "group": g, "images": n, "pixels": s["pixels"],
                         "miou": round(s["miou"], 4), "miou_road_users": round(s["miou_road_users"], 4),
                         "pixel_acc": round(s["pixel_acc"], 4),
                         "classes_present": int((cm.sum(1) > 0).sum())})
    groups = pd.DataFrame(rows)
    groups.to_csv(out / f"{a.split}_groups.csv", index=False)

    summ = summarise(total)
    summ.update({"split": a.split, "images": len(items), "drives": len({it[1] for it in items}),
                 "checkpoint": str(a.ckpt), "checkpoint_epoch": int(ck.get("epoch", -1)), "eval_scale": a.scale,
                 "zero_union_policy": "IoU = NaN when tp+fp+fn = 0; excluded from means",
                 "internal": a.split == "holdout"})
    summ = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ.items()}
    (out / f"{a.split}_summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=2))
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
