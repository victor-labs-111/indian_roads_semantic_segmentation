# data

Not in the repo. The IDD licence allows use for non-commercial research but not redistribution
of the images, masks or modified versions of them, so `data/idd_subset/` is git-ignored.

1. Register at https://idd.insaan.iiit.ac.in/ and download **IDD Segmentation** (10,003 images,
   182 drives; train 6,993 / val 981 / test 2,029). Test labels are not public.
2. Make the 480-px subset with level3Id masks (see the top of `tools/make_subset.py`):

       python tools/make_subset.py --idd /path/to/IDD_Segmentation --autonue public-code --out data/idd_subset

   Expected: 6,993 train + 981 val images, 120 + 22 drives, 0 images with new ids after the
   mask resize (`data/idd_subset/subset_info.json`).
3. `python tools/make_splits.py` writes `splits/` (already in the repo - same result).

Layout:

    data/idd_subset/leftImg8bit/{train,val}/<drive>/<id>_leftImg8bit.jpg
    data/idd_subset/gtFine/{train,val}/<drive>/<id>_gtFine_labellevel3Ids.png
    data/idd_subset/manifest.csv
