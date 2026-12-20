"""Scan-style enhancement: adaptive thresholding, CLAHE, and deskewing."""

from __future__ import annotations

import cv2
import numpy as np


def enhance_scan(
    warped: np.ndarray,
    mode: str = "adaptive",
    block_size: int = 25,
    c_value: int = 10,
) -> np.ndarray:
    """Convert a rectified document image into a clean scanned output."""
    if mode == "color":
        lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        return cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    if mode == "gray":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    block = block_size if block_size % 2 == 1 else block_size + 1
    block = max(block, 3)
    thresh = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block,
        c_value,
    )
    return thresh


def draw_corner_overlay(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Draw detected quadrilateral corners and edges for debugging/verification."""
    overlay = image.copy()
    pts = corners.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(overlay, [pts], isClosed=True, color=(0, 220, 0), thickness=4)
    labels = ["TL", "TR", "BR", "BL"]
    for idx, (x, y) in enumerate(corners.astype(np.int32)):
        cv2.circle(overlay, (int(x), int(y)), 12, (0, 80, 255), -1)
        cv2.putText(
            overlay,
            labels[idx],
            (int(x) + 14, int(y) - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return overlay
