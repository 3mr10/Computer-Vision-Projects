from pathlib import Path
from typing import List
import cv2
import numpy as np

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_images(input_dir: Path, max_width: int = 1600) -> List[np.ndarray]:
    """Load images in sorted filename order and optionally downscale for speed."""
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    paths = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )
    if len(paths) < 2:
        raise ValueError(f"Need at least 2 images to stitch in {input_dir}, found {len(paths)}.")

    images: List[np.ndarray] = []
    for path in paths:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to read image: {path}")
        if max_width and img.shape[1] > max_width:
            scale = max_width / img.shape[1]
            new_size = (max_width, int(round(img.shape[0] * scale)))
            img = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)
        images.append(img)

    return images


def save_panorama(image: np.ndarray, output_path: Path, crop_black_borders: bool = True) -> Path:
    """Optionally trim black bounding borders and write the final panorama."""
    result = crop_borders(image) if crop_black_borders else image
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(output_path), result)
    if not ok:
        raise IOError(f"Failed to write output panorama to: {output_path}")
    return output_path


def crop_borders(image: np.ndarray, pad: int = 4) -> np.ndarray:
    """Crop largest non-zero bounding box after projection/warping."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = gray > 0
    if not np.any(mask):
        return image

    coords = np.argwhere(mask)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1

    y0 = max(0, y0 - pad)
    x0 = max(0, x0 - pad)
    y1 = min(image.shape[0], y1 + pad)
    x1 = min(image.shape[1], x1 + pad)
    return image[y0:y1, x0:x1]
