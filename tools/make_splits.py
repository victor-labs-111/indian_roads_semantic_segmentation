"""Write splits/{fit,holdout,val}.csv from the subset.

fit + holdout = official train split, divided by drive (holdout = 18 drives chosen by a
salted hash, see idd_seg/data.py). val = official val split, used only for model selection.
The official test split has no public labels and is not used.

python tools/make_splits.py [data/idd_subset]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from idd_seg import data  # noqa: E402

root = sys.argv[1] if len(sys.argv) > 1 else "data/idd_subset"
train, val = data.scan(root, "train"), data.scan(root, "val")
hold = set(data.holdout_drives([d for _, d, _ in train]))
fit = [r for r in train if r[1] not in hold]
holdout = [r for r in train if r[1] in hold]
assert not ({d for _, d, _ in fit} & hold) and not ({d for _, d, _ in val} & {d for _, d, _ in train})
Path("splits").mkdir(exist_ok=True)
for name, rows in [("fit", fit), ("holdout", holdout), ("val", val)]:
    data.write_split(f"splits/{name}.csv", rows)
    print(f"{name:8s} {len(rows):5d} images {len({d for _, d, _ in rows}):4d} drives")
print("holdout drives:", " ".join(sorted(hold, key=int)))
