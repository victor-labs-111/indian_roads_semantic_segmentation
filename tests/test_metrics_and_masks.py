import numpy as np
import pytest
import torch
from PIL import Image

from idd_seg import classes, data, metrics
from idd_seg.model import LRASPP


def test_iou_two_tp_one_fp_one_fn_is_half():
    # class 1: 2 TP, 1 FP, 1 FN -> 2 / (2 + 1 + 1) = 0.5
    gt = np.array([1, 1, 1, 0, 0])
    pr = np.array([1, 1, 0, 1, 0])
    cm = metrics.confusion(gt, pr, n=2)
    pc = metrics.per_class(cm)
    assert (pc["tp"][1], pc["fp"][1], pc["fn"][1]) == (2, 1, 1)
    assert pc["iou"][1] == pytest.approx(0.5)


def test_ignore_pixels_are_not_counted():
    gt = np.array([1, 255, 255, 0])
    pr = np.array([1, 0, 1, 0])
    cm = metrics.confusion(gt, pr, n=2)
    assert cm.sum() == 2
    assert metrics.pixel_accuracy(cm) == 1.0


def test_zero_union_is_nan_and_left_out_of_mean():
    gt = np.array([0, 0, 1, 1])
    pr = np.array([0, 0, 1, 0])
    cm = metrics.confusion(gt, pr, n=3)          # class 2 never appears
    iou = metrics.per_class(cm)["iou"]
    assert np.isnan(iou[2])
    assert metrics.mean_iou(cm) == pytest.approx((2 / 3 + 1 / 2) / 2)


def test_unknown_label_raises():
    with pytest.raises(ValueError):
        metrics.confusion(np.array([30]), np.array([0]), n=26)


def test_nearest_resize_adds_no_ids_bilinear_does():
    m = np.full((9, 16), 255, np.uint8)
    m[3:6, 2:9] = 4       # person
    m[4:8, 8:14] = 9      # car
    m[0:2, :] = 25        # sky
    small = np.asarray(Image.fromarray(m).resize((5, 3), Image.NEAREST))
    assert set(np.unique(small)) <= set(np.unique(m))
    blurred = np.asarray(Image.fromarray(m).resize((5, 3), Image.BILINEAR))
    assert set(np.unique(blurred)) - set(np.unique(m))      # made-up ids appear


def test_holdout_is_drive_level_and_fixed():
    drives = [str(i) for i in range(120)]
    h = data.holdout_drives(drives)
    assert len(h) == data.HOLDOUT_DRIVES and h == data.holdout_drives(list(reversed(drives)))
    fit = set(drives) - set(h)
    assert not fit & set(h)


def test_model_output_matches_input_size():
    m = LRASPP(classes.N_CLASSES).eval()
    with torch.no_grad():
        y = m(torch.zeros(1, 3, 225, 480))
    assert y.shape == (1, classes.N_CLASSES, 225, 480)
