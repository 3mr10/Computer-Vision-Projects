"""Basic verification tests for document scanner pipeline."""

from pathlib import Path
import cv2
import numpy as np

from scanner.enhance import enhance_scan
from scanner.geometry import detect_document_corners, warp_document


def test_sample_document_pipeline():
    sample = Path(__file__).resolve().parent.parent / "samples" / "sample_doc.jpg"
    img = cv2.imread(str(sample))
    assert img is not None, "Sample document missing"

    corners, method = detect_document_corners(img, method="auto")
    assert corners.shape == (4, 2)
    assert method in ("contour", "hough", "fallback")

    warped = warp_document(img, corners, output_width=800)
    assert warped.shape[1] == 800
    assert warped.shape[0] > 400

    scanned = enhance_scan(warped, mode="adaptive")
    assert scanned.ndim == 2
    assert set(np.unique(scanned)).issubset({0, 255})
