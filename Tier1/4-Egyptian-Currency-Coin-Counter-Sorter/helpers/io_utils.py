import json
from pathlib import Path
from typing import Any, Dict
import cv2
import numpy as np

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_image(image_path: Path, max_width: int = 1600) -> np.ndarray:
    """Load an overhead coin photo and optionally downscale while keeping aspect ratio."""
    if not image_path.exists() or not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if image_path.suffix.lower() not in SUPPORTED_EXTS:
        raise ValueError(f"Unsupported image format: {image_path.suffix}")

    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read image: {image_path}")

    if max_width and img.shape[1] > max_width:
        scale = max_width / img.shape[1]
        new_size = (max_width, int(round(img.shape[0] * scale)))
        img = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)

    return img


def save_outputs(
    annotated_image: np.ndarray,
    summary: Dict[str, Any],
    output_image_path: Path,
    summary_json_path: Path | None = None,
) -> None:
    """Save the annotated output image and optional JSON summary."""
    output_image_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_image_path), annotated_image):
        raise IOError(f"Failed to write output image: {output_image_path}")

    if summary_json_path is not None:
        summary_json_path.parent.mkdir(parents=True, exist_ok=True)
        summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
