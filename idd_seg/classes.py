"""IDD level3Id classes (from helpers/anue_labels.py in AutoNUE/public-code @ 5d9a93b).

26 trainable classes, 255 = ignored (unlabeled, ego vehicle, rectification border,
out of roi, license plate). Some level3 classes merge several raw labels, e.g.
person includes animal and vehicle fallback includes caravan/trailer/train.
Note: the AutoNUE README swaps the ids of traffic sign and traffic light; this
follows the code (sign = 18, light = 19), which is what made the masks.
"""
IGNORE = 255

NAMES = [
    "road", "drivable fallback", "sidewalk", "non-drivable fallback",
    "person", "rider", "motorcycle", "bicycle", "autorickshaw", "car", "truck", "bus",
    "vehicle fallback", "curb", "wall", "fence", "guard rail", "billboard",
    "traffic sign", "traffic light", "pole", "obs-str-bar-fallback", "building",
    "bridge", "vegetation", "sky",
]
N_CLASSES = len(NAMES)

ROAD_USERS = list(range(4, 13))   # person .. vehicle fallback
