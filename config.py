from pathlib import Path
import os

import torch

ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT / "checkpoints"
ASSET_DIR = ROOT / "assets"
STYLE_DIR = ASSET_DIR / "styles"
SAMPLE_DIR = ASSET_DIR / "samples"
OUTPUT_DIR = ROOT / "outputs"
CACHE_DIR = ROOT / ".cache"

for path in (CHECKPOINT_DIR, STYLE_DIR, SAMPLE_DIR, OUTPUT_DIR, CACHE_DIR):
    path.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
