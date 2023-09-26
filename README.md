# idd-road-seg

Semantic segmentation of Indian road scenes with a compact model (LR-ASPP head on a MobileNetV3-Large
backbone, 3.2 M parameters), trained and evaluated on the India Driving Dataset (IDD) at 480 px width.
Questions: which road-user classes are hard for a small model, and how much does performance change between
drives? All results are offline benchmark numbers on this subset, nothing more.

## Data

- **IDD Segmentation** (https://idd.insaan.iiit.ac.in/), the 10,003-image / 182-drive release: train 6,993
  images (120 drives), val 981 (22), test 2,029 (40, labels not public). Downloaded after registering and
  accepting the IDD Research Use License (non-commercial; no redistribution of the data or modified versions).
  **No images or masks are in this repo.** Not IDD-Lite (that is a separate, 7-class variant).
- **Taxonomy:** level3Id - 26 trainable classes + 255 ignore, mapping from raw labels to level3Id taken from
  `helpers/anue_labels.py` of AutoNUE/public-code at commit 5d9a93b. Masks are rasterised from the polygon
  JSONs with the official AutoNUE function. See `idd_seg/classes.py` (note: the AutoNUE README swaps the
  ids of traffic sign and traffic light; the code, which made the masks, has sign = 18, light = 19).
- **Subset:** `tools/make_subset.py` - images resized to 480 px wide (bilinear), masks with nearest neighbour
  (checked: no new ids in any of the 7,974 masks). Setup in `data/README.md`.
- **Splits** (`splits/*.csv`, `tools/make_splits.py`): official val is kept as is and used **only for choosing
  the epoch**. Because test labels are not public, 18 of the 120 official train drives (salted hash, fixed before
  training) are held out as an **internal test set**: `fit` 5,944 images / 102 drives, `holdout` 1,049 / 18,
  `val` 981 / 22. No drive appears in two splits (checked in `make_splits.py` and the tests).
- IDD does not say which drive is from Hyderabad and which from Bangalore, so locations can't be compared;
  drives and frame shapes can.

## Model and training

- `idd_seg/model.py`: MobileNetV3-Large features at stride 8 and 32 (timm `mobilenetv3_large_100`), LR-ASPP head.
  ImageNet weights `timm/mobilenetv3_large_100.ra_in1k` (Hugging Face, revision 6bb94b5, Apache-2.0).
- `train.py`: pixel cross-entropy with `ignore_index=255`, AdamW (lr 1e-3, wd 1e-4), cosine schedule, batch 8,
  random 224x448 crops + horizontal flip, 8 epochs, seed 0. Validation mIoU after every epoch; `best.pt` = best
  val epoch. CPU only; training is deterministic (a repeated run gives identical weights) and resumable.
- Toy runs first (400 fit images, 2 epochs, 200 val images): ImageNet init 0.188 val mIoU vs 0.100 from scratch
  (`runs/toy_*`).

## Metrics

- Confusion matrix over all pixels of a split after removing ignore pixels (255); IoU = TP / (TP + FP + FN)
  per class; mean IoU over the 26 classes; road-user mIoU over person, rider, motorcycle, bicycle, autorickshaw,
  car, truck, bus, vehicle fallback. Pixel accuracy = correct / non-ignored pixels. Support = ground-truth
  pixels per class.
- Zero-union policy: if TP + FP + FN = 0 the IoU is undefined (NaN) and the class is left out of the mean.
  This never happens for the full splits; it does for some single drives.
- Evaluated at the subset resolution (480 px wide). Results by drive are pooled per drive.

## Results

| model | split | mIoU | road-user mIoU | pixel acc |
| --- | --- | --- | --- | --- |
| main (224x448 crops) | val (used for selection) | 0.4635 | 0.4815 | 0.8401 |
| main | **holdout (internal test, 18 drives)** | **0.4444** | **0.4647** | 0.8262 |
| half resolution (240 px, 112x224 crops) | val | 0.3892 | 0.3723 | 0.8032 |
| half resolution | holdout | 0.3743 | 0.3673 | 0.7856 |

Best epoch: 7 of 8 for the main run (`epoch` 6 in `history.csv`, which counts from 0), 8 for half resolution.
The val numbers are optimistic because val chose the epoch; the holdout numbers are the internal test. All of
this is a 480-px subset, not the official benchmark resolution or test set.

![per-class IoU](results/figures/per_class_iou.png)

**Road users (holdout IoU, recall, main confusion):**

| class | IoU | recall | most often predicted as |
| --- | --- | --- | --- |
| bus | 0.741 | 0.85 | car |
| car | 0.705 | 0.85 | road |
| autorickshaw | 0.657 | 0.79 | road, car |
| truck | 0.605 | 0.74 | car |
| motorcycle | 0.477 | 0.68 | road |
| rider | 0.394 | 0.56 | motorcycle (22% of rider pixels) |
| person | 0.368 | 0.49 | obs-str-bar-fallback, rider, road |
| vehicle fallback | 0.138 | 0.17 | car (30%), truck |
| bicycle | 0.096 | 0.10 | motorcycle (30%), road |

- Large vehicles are fine; the hard road users are the small or ambiguous ones. Bicycle is rare (0.025% of fit
  pixels) and mostly read as motorcycle; "vehicle fallback" (the catch-all for other vehicles, which also absorbs
  caravan, trailer and train) is mostly read as car or truck; riders bleed into their motorcycles.
- Outside road users, traffic light is never predicted correctly (IoU 0 on both splits, ~15k pixels each) and
  traffic sign differs hugely between splits (val 0.57, holdout 0.08) - with so few pixels a couple of drives
  decide the number.
- Half resolution costs 0.07 mIoU on the holdout; the small classes lose most relative to their level
  (bicycle 0.096 -> 0.012, vehicle fallback 0.138 -> 0.036, pole 0.218 -> 0.103), road and curb hardly change.

**Across drives** (`results/main/holdout_groups.csv`, `val_groups.csv`): per-drive mIoU ranges from 0.23 to 0.44
on the holdout (median 0.37) and 0.26 to 0.43 on val. Per-drive mIoU is lower than the pooled number because
each drive has few pixels of the rare classes. The worst drive in each split is the only one with a different
frame shape (holdout drive 136, 1280x600 frames: 0.23; val drive 153, 1280x964: 0.26), so camera setup and
drive are mixed up here - I can't tell which one matters.

![training curves](results/figures/training_curves.png)

## Setup

Python 3.11, CPU is enough (2 cores: ~13 min per epoch for the main run, ~5 min at half resolution).

```
pip install -r requirements.txt
python tools/get_weights.py          # ImageNet weights -> weights/
# data: see data/README.md
pytest
```

## Reproduce

```
python tools/make_splits.py                                  # same files as splits/
python train.py --out runs/main --epochs 8                   # ~1 h 45 min on 2 CPU cores
python train.py --out runs/lowres --epochs 8 --scale 0.5 --crop 112 224
python evaluate.py runs/main/best.pt --split val
python evaluate.py runs/main/best.pt --split holdout
python evaluate.py runs/lowres/best.pt --split val --scale 0.5
python evaluate.py runs/lowres/best.pt --split holdout --scale 0.5
python make_figures.py                                       # examples go to figures_local/ (not committed)
```

`runs/main/best.pt` and `runs/lowres/best.pt` are the checkpoints the results come from (13 MB each; trained
models are allowed by the IDD licence as derivative works). The notebook `notebooks/01_explore.ipynb` has the
split sizes, frame shapes, class frequencies and a toy mask-resizing example.

## Limitations

- 480-px subset, one seed, one small model, 8 epochs on CPU; no tuning beyond picking the epoch on val.
- The holdout is internal (18 drives of the official train split), not the official IDD test set.
- Per-class numbers for rare classes rest on a few thousand pixels in a few drives.
- No location labels; drive and camera setup are confounded.
- Offline benchmark results only - nothing here says how a model would behave on a vehicle.

## Credits

India Driving Dataset: G. Varma, A. Subramanian, A. Namboodiri, M. Chandraker, C. V. Jawahar, "IDD: A Dataset
for Exploring Problems of Autonomous Navigation in Unconstrained Environments", WACV 2019.
https://idd.insaan.iiit.ac.in/ - used under the IDD Research Use License (non-commercial).
LR-ASPP / MobileNetV3: A. Howard et al., "Searching for MobileNetV3", ICCV 2019. Backbone and weights: timm.
