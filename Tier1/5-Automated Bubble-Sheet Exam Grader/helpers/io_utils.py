import csv
import json
from pathlib import Path
from typing import Any, Dict, List
import cv2
import numpy as np

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_image(image_path: Path, max_width: int = 1800) -> np.ndarray:
    """Load a photographed/scanned bubble sheet and optionally downscale."""
    if not image_path.exists() or not image_path.is_file():
        raise FileNotFoundError(f"Sheet image not found: {image_path}")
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


def list_sheet_images(input_dir: Path) -> List[Path]:
    """Return sorted supported sheet images in a folder."""
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    paths = [
        p for p in sorted(input_dir.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    ]
    if not paths:
        raise FileNotFoundError(f"No supported sheet images found in: {input_dir}")
    return paths


def save_grading_outputs(
    output_dir: Path,
    student_rows: List[Dict[str, Any]],
    item_analysis_rows: List[Dict[str, Any]],
    review_queue: List[Dict[str, Any]],
    annotated_images: Dict[str, np.ndarray],
) -> None:
    """Save student scores CSV, item analysis CSV, manual review JSON, and overlays."""
    output_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir = output_dir / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    # 1. Per-student scores CSV
    scores_path = output_dir / "student_scores.csv"
    score_fields = [
        "student_id",
        "source_file",
        "correct",
        "total_questions",
        "score_percent",
        "blank_count",
        "ambiguous_count",
        "needs_manual_review",
        "review_reasons",
        "rectification_method",
    ]
    with scores_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=score_fields)
        writer.writeheader()
        for row in student_rows:
            writer.writerow({k: row.get(k, "") for k in score_fields})

    # 2. Item analysis (facility index per question) CSV
    item_path = output_dir / "item_analysis.csv"
    item_fields = [
        "question",
        "correct_option",
        "num_graded",
        "num_correct",
        "facility_index",
        "difficulty_band",
        "blank_count",
        "ambiguous_count",
    ]
    with item_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=item_fields)
        writer.writeheader()
        for row in item_analysis_rows:
            writer.writerow({k: row.get(k, "") for k in item_fields})

    # 3. Manual review queue JSON (stretch goal)
    review_path = output_dir / "manual_review_queue.json"
    review_path.write_text(json.dumps(review_queue, indent=2), encoding="utf-8")

    # 4. Annotated sheet images
    for stem, img in annotated_images.items():
        out_img = overlays_dir / f"{stem}_graded.png"
        cv2.imwrite(str(out_img), img)
