"""Train the LR-ASPP model on splits/fit.csv, pick the epoch on splits/val.csv.

python train.py --out runs/main --epochs 8
python train.py --out runs/toy --epochs 2 --subset 200 --no-pretrained

Resumes from <out>/last.pt if it exists (an epoch's shuffling and crops depend only on
the seed and the epoch number, so a resumed run follows the same path).
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from idd_seg import classes, data, metrics
from idd_seg.model import LRASPP, WEIGHTS_FILE


def evaluate(model, ds, scale=1.0):
    """confusion matrix at the subset's resolution; predictions from a scaled input are
    upsampled (bilinear on the logits) back to the mask size"""
    model.eval()
    cm = np.zeros((classes.N_CLASSES, classes.N_CLASSES), dtype=np.int64)
    with torch.no_grad():
        for i in range(len(ds)):
            img, mask = ds[i]
            x = img[None]
            if scale != 1.0:
                x = F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False)
            logits = model(x)
            if logits.shape[-2:] != mask.shape:
                logits = F.interpolate(logits, size=mask.shape, mode="bilinear", align_corners=False)
            cm += metrics.confusion(mask.numpy(), logits.argmax(1)[0].numpy())
    return cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/idd_subset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--crop", type=int, nargs=2, default=[224, 448])
    ap.add_argument("--scale", type=float, default=1.0, help="shrink images/masks before cropping")
    ap.add_argument("--subset", type=int, default=0, help="use only the first N fit images (sorted)")
    ap.add_argument("--val-subset", type=int, default=0)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fit = data.read_split("splits/fit.csv")
    val = data.read_split("splits/val.csv")
    if a.subset:
        fit = fit[:: max(1, len(fit) // a.subset)][: a.subset]
    if a.val_subset:
        val = val[:: max(1, len(val) // a.val_subset)][: a.val_subset]
    train_ds = data.IDDSeg(a.data, fit, train=True, crop_hw=tuple(a.crop), scale=a.scale)
    val_ds = data.IDDSeg(a.data, val, train=False)

    model = LRASPP(classes.N_CLASSES, weights=None if a.no_pretrained else WEIGHTS_FILE)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(fit) / a.batch)
    total = steps_per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    start, best = 0, -1.0
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"] + 1, ck["best"]
        print("resuming at epoch", start)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2) + "\n")
    hist_path = out / "history.csv"
    if start == 0:
        with open(hist_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_miou", "val_pixel_acc", "lr_end", "seconds"])

    for ep in range(start, a.epochs):
        t0 = time.time()
        model.train()
        order = np.random.default_rng(a.seed * 1000 + ep).permutation(len(fit))
        train_ds.rng = np.random.default_rng(a.seed * 1000 + ep + 500)
        losses = []
        for s in range(steps_per_epoch):
            idx = order[s * a.batch:(s + 1) * a.batch]
            xs, ys = zip(*(train_ds[int(i)] for i in idx))
            x, y = torch.stack(xs), torch.stack(ys)
            loss = F.cross_entropy(model(x), y, ignore_index=classes.IGNORE)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
            if s % 100 == 0:
                print(f"epoch {ep} step {s}/{steps_per_epoch} loss {np.mean(losses[-100:]):.3f}", flush=True)
        cm = evaluate(model, val_ds, scale=a.scale)
        miou, acc = metrics.mean_iou(cm), metrics.pixel_accuracy(cm)
        with open(hist_path, "a", newline="") as f:
            csv.writer(f).writerow([ep, f"{np.mean(losses):.4f}", f"{miou:.4f}", f"{acc:.4f}",
                                    f"{sched.get_last_lr()[0]:.2e}", round(time.time() - t0)])
        print(f"epoch {ep}: loss {np.mean(losses):.3f} val mIoU {miou:.4f} acc {acc:.4f}", flush=True)
        if miou > best:
            best = miou
            torch.save({"model": model.state_dict(), "epoch": ep, "val_miou": miou}, out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep, "best": best}, out / "last.pt")


if __name__ == "__main__":
    main()
