from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class ImageSample:
    path: Path
    label: str
    source: str  # e.g., "public" or "local"


def discover_classes(data_dir: Path) -> List[str]:
    """Discover sorted class folder names under data_dir."""
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")
    classes = sorted(
        p.name for p in data_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    if not classes:
        raise ValueError(f"No class subdirectories found in {data_dir}")
    return classes


def load_split_samples(data_dir: Path) -> List[ImageSample]:
    """Load labeled samples from <data_dir>/<class_name>/*.jpg (optional <class>/local/)."""
    classes = discover_classes(data_dir)
    samples: List[ImageSample] = []

    for cls in classes:
        cls_dir = data_dir / cls
        for p in sorted(cls_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
                source = "local" if "local" in p.parts else "public"
                samples.append(ImageSample(path=p, label=cls, source=source))

    if not samples:
        raise ValueError(f"No images found under {data_dir}")
    return samples


def split_samples(
    samples: List[ImageSample],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[ImageSample], List[ImageSample]]:
    """Deterministic stratified-ish train/val split."""
    by_label: Dict[str, List[ImageSample]] = {}
    for s in samples:
        by_label.setdefault(s.label, []).append(s)

    rng = np.random.default_rng(seed)
    train_out: List[ImageSample] = []
    val_out: List[ImageSample] = []

    for label in sorted(by_label.keys()):
        items = list(by_label[label])
        order = rng.permutation(len(items))
        items = [items[i] for i in order]
        n_val = max(1, int(round(len(items) * val_ratio))) if len(items) >= 3 else 0
        val_out.extend(items[:n_val])
        train_out.extend(items[n_val:])

    return train_out, val_out
