"""Download the ImageNet weights used by the model (pinned revision) to weights/."""
import hashlib
import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from idd_seg.model import WEIGHTS_FILE, WEIGHTS_REPO, WEIGHTS_REVISION  # noqa: E402

p = hf_hub_download(WEIGHTS_REPO, "model.safetensors", revision=WEIGHTS_REVISION)
Path(WEIGHTS_FILE).parent.mkdir(exist_ok=True)
shutil.copy(p, WEIGHTS_FILE)
print(WEIGHTS_FILE, hashlib.sha256(Path(WEIGHTS_FILE).read_bytes()).hexdigest())
