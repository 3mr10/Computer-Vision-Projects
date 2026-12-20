"""Optional multi-page PDF export using Pillow."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable
import cv2
from PIL import Image


def images_to_pdf(image_paths: Iterable[Path], output_pdf: Path) -> Path:
    """Combine processed document images into a single PDF file."""
    pil_images: list[Image.Image] = []
    for p in image_paths:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        if img.ndim == 2:
            pil = Image.fromarray(img, mode="L").convert("RGB")
        else:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb, mode="RGB")
        pil_images.append(pil)

    if not pil_images:
        raise ValueError("No valid images found to export to PDF.")

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    first, rest = pil_images[0], pil_images[1:]
    first.save(str(output_pdf), save_all=True, append_images=rest)
    return output_pdf
