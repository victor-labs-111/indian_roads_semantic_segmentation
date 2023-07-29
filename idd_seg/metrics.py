"""Confusion matrix, IoU, pixel accuracy.

Ignored pixels (label 255) are removed before anything is counted.
Zero-union policy: a class with no ground-truth pixels and no predicted pixels
has IoU = NaN and is left out of the mean (it is not counted as 0 or 1).
"""
import numpy as np

from .classes import IGNORE, N_CLASSES


def confusion(gt, pred, n=N_CLASSES):
    """rows = ground truth, columns = prediction"""
    gt = np.asarray(gt).ravel()
    pred = np.asarray(pred).ravel()
    keep = gt != IGNORE
    gt, pred = gt[keep].astype(np.int64), pred[keep].astype(np.int64)
    if gt.size and (gt.max() >= n or pred.max() >= n):
        raise ValueError("label outside 0..n-1 that is not the ignore id")
    return np.bincount(gt * n + pred, minlength=n * n).reshape(n, n)


def per_class(cm):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    union = tp + fp + fn
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, tp / union, np.nan)
    return {"tp": tp, "fp": fp, "fn": fn, "support": cm.sum(1), "iou": iou}


def mean_iou(cm, classes=None):
    iou = per_class(cm)["iou"]
    if classes is not None:
        iou = iou[classes]
    return float(np.nanmean(iou)) if np.any(~np.isnan(iou)) else float("nan")


def pixel_accuracy(cm):
    total = cm.sum()
    return float(np.trace(cm) / total) if total else float("nan")
