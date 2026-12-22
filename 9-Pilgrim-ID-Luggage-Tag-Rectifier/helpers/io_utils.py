import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import cv2
import numpy as np

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_image(image_path: Path, max_width: int = 1800) -> np.ndarray:
    """Load an ID card or luggage-tag image and optionally downscale."""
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


def load_ground_truth_text(gt_dir: Optional[Path], stem: str) -> Optional[str]:
    """Load optional ground-truth transcription text for CER/character accuracy."""
    if gt_dir is None or not gt_dir.exists():
        return None
    txt_path = gt_dir / f"{stem}.txt"
    if not txt_path.exists():
        return None
    return txt_path.read_text(encoding="utf-8").strip()


def save_rectification_outputs(
    output_dir: Path,
    records: List[Dict[str, Any]],
    rectified_images: Dict[str, np.ndarray],
    enhanced_images: Dict[str, np.ndarray],
    ocr_texts: Dict[str, str],
) -> None:
    """Save rectified images, ISP-enhanced images, OCR text files, CSV, and JSON report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rect_dir = output_dir / "rectified"
    enh_dir = output_dir / "enhanced"
    ocr_dir = output_dir / "ocr"
    rect_dir.mkdir(parents=True, exist_ok=True)
    enh_dir.mkdir(parents=True, exist_ok=True)
    ocr_dir.mkdir(parents=True, exist_ok=True)

    for stem, img in rectified_images.items():
        cv2.imwrite(str(rect_dir / f"{stem}_rect.png"), img)
    for stem, img in enhanced_images.items():
        cv2.imwrite(str(enh_dir / f"{stem}_isp.png"), img)
    for stem, text in ocr_texts.items():
        (ocr_dir / f"{stem}.txt").write_text(text, encoding="utf-8")

    csv_path = output_dir / "summary.csv"
    fields = [
        "source_file",
        "rectification_method",
        "ocr_status",
        "char_accuracy_pct",
        "cer",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k, "") for k in fields})

    json_path = output_dir / "summary.json"
    json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
