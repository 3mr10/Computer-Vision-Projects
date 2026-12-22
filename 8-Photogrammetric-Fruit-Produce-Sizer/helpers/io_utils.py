import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List
import cv2
import numpy as np

from .sizer import ProduceMeasurement

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_image(image_path: Path, max_width: int = 1800) -> np.ndarray:
    """Load a produce image and optionally downscale while preserving aspect ratio."""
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


def list_images(input_dir: Path) -> List[Path]:
    """Return sorted supported images in a directory."""
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    paths = [
        p for p in sorted(input_dir.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    ]
    if not paths:
        raise FileNotFoundError(f"No images found in: {input_dir}")
    return paths


def save_measurement_outputs(
    output_dir: Path,
    records: List[Dict[str, Any]],
    overlays: Dict[str, np.ndarray],
    masks: Dict[str, np.ndarray],
) -> None:
    """Save CSV measurements, JSON report, annotated overlays, and segmentation masks."""
    output_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir = output_dir / "overlays"
    masks_dir = output_dir / "masks"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "measurements.csv"
    fields = [
        "source_file",
        "item_index",
        "length_mm",
        "width_mm",
        "equivalent_diameter_mm",
        "area_mm2",
        "aspect_ratio",
        "ripeness_grade",
        "mean_hue",
        "mean_sat",
        "mean_val",
        "segmentation_method",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k, "") for k in fields})

    json_path = output_dir / "measurements.json"
    json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    for stem, img in overlays.items():
        cv2.imwrite(str(overlays_dir / f"{stem}_measured.png"), img)
    for stem, mask in masks.items():
        cv2.imwrite(str(masks_dir / f"{stem}_mask.png"), mask)


def measurements_to_rows(source_file: str, items: List[ProduceMeasurement]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for item in items:
        d = asdict(item)
        d["source_file"] = source_file
        rows.append(d)
    return rows
