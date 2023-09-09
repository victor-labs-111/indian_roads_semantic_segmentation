"""Figures.

results/figures/: training curves and per-class IoU (numbers only, no IDD pixels).
figures_local/:   prediction examples (image | ground truth | prediction). NOT committed:
                  the IDD licence does not allow redistributing the images or masks.

python make_figures.py [--examples 6]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from idd_seg import classes, data
from idd_seg.model import LRASPP

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="main")
ap.add_argument("--compare", default="lowres")
ap.add_argument("--examples", type=int, default=6)
a = ap.parse_args()
FIG = Path("results/figures")
FIG.mkdir(parents=True, exist_ok=True)

# training curves
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
for run, style in [(a.run, "o-"), (a.compare, "s--")]:
    p = Path("runs") / run / "history.csv"
    if not p.exists():
        continue
    h = pd.read_csv(p)
    ax[0].plot(h.epoch + 1, h.train_loss, style, label=run)
    ax[1].plot(h.epoch + 1, h.val_miou, style, label=run)
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("train loss (pixel cross-entropy)")
ax[1].set_xlabel("epoch"); ax[1].set_ylabel("val mIoU (26 classes)")
for x in ax:
    x.grid(alpha=0.3); x.legend()
fig.tight_layout()
fig.savefig(FIG / "training_curves.png", dpi=110)

# per-class IoU, val and internal holdout
res = Path("results") / a.run
fig, ax = plt.subplots(figsize=(11, 4))
w = 0.4
for k, (split, color) in enumerate([("val", "tab:blue"), ("holdout", "tab:orange")]):
    t = pd.read_csv(res / f"{split}_per_class.csv")
    ax.bar(t.class_id + (k - 0.5) * w, t.iou, w, color=color, label=split + (" (internal)" if split == "holdout" else ""))
ax.set_xticks(range(classes.N_CLASSES))
ax.set_xticklabels(classes.NAMES, rotation=70, ha="right", fontsize=8)
for i in classes.ROAD_USERS:
    ax.get_xticklabels()[i].set_color("darkred")
ax.set_ylabel("IoU"); ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.3); ax.legend()
ax.set_title("per-class IoU (road users in red)")
fig.tight_layout()
fig.savefig(FIG / "per_class_iou.png", dpi=110)

# prediction examples -> figures_local/ (git-ignored)
if a.examples:
    local = Path("figures_local")
    local.mkdir(exist_ok=True)
    pal = np.random.default_rng(3).integers(0, 255, (256, 3)).astype(np.uint8)
    pal[classes.IGNORE] = 0
    model = LRASPP(classes.N_CLASSES)
    model.load_state_dict(torch.load(Path("runs") / a.run / "best.pt")["model"])
    model.eval()
    items = data.read_split("splits/holdout.csv")
    for it in items[:: max(1, len(items) // a.examples)][: a.examples]:
        ds = data.IDDSeg("data/idd_subset", [it])
        x, m = ds[0]
        with torch.no_grad():
            p = model(x[None]).argmax(1)[0].numpy()
        img = np.asarray(ds.load(0)[0])
        fig, ax = plt.subplots(1, 3, figsize=(12, 2.6))
        for axx, im, t in zip(ax, [img, pal[m.numpy()], pal[p]], ["image", "ground truth", "prediction"]):
            axx.imshow(im); axx.set_title(t, fontsize=8); axx.axis("off")
        fig.tight_layout()
        fig.savefig(local / f"example_{it[1]}_{it[2]}.png", dpi=90)
        plt.close(fig)
print("figures written")
