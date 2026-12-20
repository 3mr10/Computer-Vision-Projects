"""Corner detection, ordering, and perspective homography rectification."""

from __future__ import annotations

from typing import Tuple
import cv2
import numpy as np


def order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points consistently as [top-left, top-right, bottom-right, bottom-left]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _line_intersection(line1: Tuple[float, float, float], line2: Tuple[float, float, float]) -> Tuple[float, float] | None:
    """Compute intersection of two lines given in ax + by + c = 0 form."""
    a1, b1, c1 = line1
    a2, b2, c2 = line2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-6:
        return None
    x = (b1 * c2 - b2 * c1) / det
    y = (c1 * a2 - c2 * a1) / det
    return (x, y)


def detect_corners_contour(image: np.ndarray) -> np.ndarray | None:
    """Find 4 document corners using Canny edges, largest 4-vertex contour, or minAreaRect fallback."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 130)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    img_area = float(image.shape[0] * image.shape[1])
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for cnt in contours[:15]:
        area = cv2.contourArea(cnt)
        if area < 0.03 * img_area or area > 0.95 * img_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_points(approx.reshape(4, 2).astype(np.float32))

    # Fallback: rotated bounding box of the largest non-border contour
    for cnt in contours[:10]:
        area = cv2.contourArea(cnt)
        if 0.03 * img_area <= area <= 0.90 * img_area:
            rect = cv2.minAreaRect(cnt)
            box = cv2.boxPoints(rect)
            return order_points(box.astype(np.float32))

    return None


def detect_corners_hough(image: np.ndarray) -> np.ndarray | None:
    """Fallback corner detector using HoughLinesP edge clustering and line intersections."""
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=80,
        minLineLength=int(min(h, w) * 0.25),
        maxLineGap=25,
    )
    if lines is None or len(lines) < 4:
        return None

    horiz = []
    vert = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx = x2 - x1
        dy = y2 - y1
        if abs(dx) < 1e-5 and abs(dy) < 1e-5:
            continue
        angle = abs(np.degrees(np.arctan2(dy, dx)))
        a = float(y1 - y2)
        b = float(x2 - x1)
        c = float(x1 * y2 - x2 * y1)
        norm = np.hypot(a, b)
        if norm < 1e-6:
            continue
        line = (a / norm, b / norm, c / norm)
        if angle < 35 or angle > 145:
            horiz.append((np.mean([y1, y2]), line))
        elif 55 < angle < 125:
            vert.append((np.mean([x1, x2]), line))

    if len(horiz) < 2 or len(vert) < 2:
        return None

    horiz.sort(key=lambda item: item[0])
    vert.sort(key=lambda item: item[0])

    top_line = horiz[0][1]
    bot_line = horiz[-1][1]
    left_line = vert[0][1]
    right_line = vert[-1][1]

    candidates = [
        _line_intersection(top_line, left_line),
        _line_intersection(top_line, right_line),
        _line_intersection(bot_line, right_line),
        _line_intersection(bot_line, left_line),
    ]
    if any(pt is None for pt in candidates):
        return None

    pts = np.array(candidates, dtype=np.float32)
    margin_x = w * 0.35
    margin_y = h * 0.35
    if np.any(pts[:, 0] < -margin_x) or np.any(pts[:, 0] > w + margin_x):
        return None
    if np.any(pts[:, 1] < -margin_y) or np.any(pts[:, 1] > h + margin_y):
        return None
    return order_points(pts)


def detect_document_corners(image: np.ndarray, method: str = "auto") -> Tuple[np.ndarray, str]:
    """Detect document corners using contour approximation, Hough fallback, or full-frame fallback."""
    if method in ("auto", "contour"):
        pts = detect_corners_contour(image)
        if pts is not None:
            return pts, "contour"
    if method in ("auto", "hough"):
        pts = detect_corners_hough(image)
        if pts is not None:
            return pts, "hough"

    h, w = image.shape[:2]
    fallback = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    return fallback, "fallback"


def warp_document(image: np.ndarray, corners: np.ndarray, output_width: int | None = None) -> np.ndarray:
    """Apply four-point perspective homography warp to rectify a document."""
    rect = order_points(corners)
    (tl, tr, br, bl) = rect

    width_a = np.hypot(br[0] - bl[0], br[1] - bl[1])
    width_b = np.hypot(tr[0] - tl[0], tr[1] - tl[1])
    max_width = max(int(round(max(width_a, width_b))), 100)

    height_a = np.hypot(tr[0] - br[0], tr[1] - br[1])
    height_b = np.hypot(tl[0] - bl[0], tl[1] - bl[1])
    max_height = max(int(round(max(height_a, height_b))), 100)

    if output_width is not None and output_width > 0:
        aspect = max_height / max_width
        max_width = output_width
        max_height = max(int(round(output_width * aspect)), 100)

    dst = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype=np.float32,
    )

    homography = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, homography, (max_width, max_height))
