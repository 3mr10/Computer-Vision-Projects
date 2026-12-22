from typing import Optional, Tuple
import cv2
import numpy as np


def order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1).reshape(-1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def detect_document_corners(bgr: np.ndarray) -> Optional[np.ndarray]:
    """Detect the largest 4-corner quadrilateral corresponding to an ID card or luggage tag."""
    h, w = bgr.shape[:2]
    img_area = float(h * w)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for cnt in contours[:15]:
        area = cv2.contourArea(cnt)
        if area < img_area * 0.12:
            break
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_points(approx)
    return None


def rectify_document(
    bgr: np.ndarray,
    out_width: int = 1000,
    out_height: int = 630,
    margin_px: int = 24,
) -> Tuple[np.ndarray, str]:
    """Rectify a tilted/angled ID card or tag to a canonical front-facing plane."""
    src_pts = detect_document_corners(bgr)
    if src_pts is None:
        resized = cv2.resize(bgr, (out_width, out_height), interpolation=cv2.INTER_CUBIC)
        return resized, "fallback_resize_no_quad"

    dst_pts = np.array(
        [
            [margin_px, margin_px],
            [out_width - margin_px, margin_px],
            [out_width - margin_px, out_height - margin_px],
            [margin_px, out_height - margin_px],
        ],
        dtype=np.float32,
    )
    H, _ = cv2.findHomography(src_pts, dst_pts, method=cv2.RANSAC)
    if H is None:
        resized = cv2.resize(bgr, (out_width, out_height), interpolation=cv2.INTER_CUBIC)
        return resized, "fallback_resize_homography_failed"

    warped = cv2.warpPerspective(bgr, H, (out_width, out_height), flags=cv2.INTER_CUBIC)
    return warped, "homography_4_corners"
