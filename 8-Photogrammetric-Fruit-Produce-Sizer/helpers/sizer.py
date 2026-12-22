from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np


@dataclass
class ProduceMeasurement:
    item_index: int
    bbox: Tuple[int, int, int, int]
    length_mm: float
    width_mm: float
    equivalent_diameter_mm: float
    area_mm2: float
    aspect_ratio: float
    ripeness_grade: str
    mean_hue: float
    mean_sat: float
    mean_val: float
    segmentation_method: str


def compute_plane_scale_mm_per_px(
    ref_length_mm: Optional[float],
    ref_length_px: Optional[float],
    fallback_mm_per_px: float = 0.25,
) -> Tuple[float, str]:
    """Compute mm-per-pixel scale on the reference plane (e.g., ruler or calibration card)."""
    if ref_length_mm and ref_length_mm > 0 and ref_length_px and ref_length_px > 0:
        scale = float(ref_length_mm) / float(ref_length_px)
        return scale, f"ref_object({ref_length_mm}mm/{ref_length_px:.1f}px)"
    return float(fallback_mm_per_px), "fallback_default_scale"


def _segment_otsu(gray: np.ndarray, min_area_px: int) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    # Try both polarities (dark produce on light card vs bright produce on dark card)
    _, mask_inv = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, mask_pos = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Prefer the mask whose interior has fewer border-touching blobs
    h, w = gray.shape
    border = np.zeros_like(gray, dtype=np.uint8)
    border[0:4, :] = 255
    border[-4:, :] = 255
    border[:, 0:4] = 255
    border[:, -4:] = 255

    border_inv = int(np.count_nonzero(cv2.bitwise_and(mask_inv, border)))
    border_pos = int(np.count_nonzero(cv2.bitwise_and(mask_pos, border)))
    mask = mask_inv if border_inv <= border_pos else mask_pos

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Filter out tiny specks
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean = np.zeros_like(mask)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area_px:
            cv2.drawContours(clean, [cnt], -1, 255, -1)
    return clean


def _segment_grabcut(bgr: np.ndarray, init_mask: np.ndarray, iterations: int = 4) -> np.ndarray:
    h, w = bgr.shape[:2]
    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)

    # Dilate/erode Otsu seed to initialize probable foreground & background
    kernel_fg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    kernel_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    fg_seed = cv2.erode(init_mask, kernel_fg, iterations=1)
    bg_keep = cv2.dilate(init_mask, kernel_bg, iterations=1)

    gc_mask[bg_keep == 0] = cv2.GC_BGD
    gc_mask[fg_seed > 0] = cv2.GC_FGD

    # GrabCut requires at least some GC_FGD and GC_BGD pixels
    if np.count_nonzero(gc_mask == cv2.GC_FGD) < 50 or np.count_nonzero(gc_mask == cv2.GC_BGD) < 50:
        return init_mask

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, gc_mask, None, bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return init_mask

    out = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel, iterations=1)
    return out


def segment_produce(
    bgr: np.ndarray,
    method: str = "grabcut",
    min_area_px: int = 1200,
) -> Tuple[np.ndarray, str]:
    """Segment produce items from the background using Otsu or Otsu-seeded GrabCut."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    otsu_mask = _segment_otsu(gray, min_area_px=min_area_px)

    if method.lower() == "otsu":
        return otsu_mask, "otsu"

    gc_mask = _segment_grabcut(bgr, otsu_mask)
    if np.count_nonzero(gc_mask) < min_area_px:
        return otsu_mask, "otsu_fallback"
    return gc_mask, "grabcut"


def classify_ripeness_hsv(bgr: np.ndarray, item_mask: np.ndarray) -> Tuple[str, float, float, float]:
    """Simple HSV color heuristic for ripeness/grade (works well for tomatoes, dates, mangoes)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    pixels = hsv[item_mask > 0]
    if len(pixels) == 0:
        return "unknown", 0.0, 0.0, 0.0

    # OpenCV H in [0, 179]: green ~[35, 85], amber/yellow ~[15, 34], red/ripe ~[0, 14] or [165, 179]
    h_vals = pixels[:, 0].astype(np.float32)
    s_vals = pixels[:, 1].astype(np.float32)
    v_vals = pixels[:, 2].astype(np.float32)

    mean_h = float(np.mean(h_vals))
    mean_s = float(np.mean(s_vals))
    mean_v = float(np.mean(v_vals))

    red_ratio = float(np.mean(((h_vals <= 14) | (h_vals >= 165)) & (s_vals >= 60)))
    green_ratio = float(np.mean((h_vals >= 35) & (h_vals <= 85) & (s_vals >= 45)))
    dark_ratio = float(np.mean(v_vals < 65))

    if red_ratio >= 0.35:
        grade = "ripe_red"
    elif dark_ratio >= 0.55:
        grade = "dark_cured_date"
    elif green_ratio >= 0.35:
        grade = "unripe_green"
    elif 15 <= mean_h <= 34:
        grade = "turning_amber"
    else:
        grade = "mixed_grade"

    return grade, round(mean_h, 1), round(mean_s, 1), round(mean_v, 1)


def measure_produce_image(
    bgr: np.ndarray,
    mm_per_px: float,
    method: str = "grabcut",
    min_area_px: int = 1200,
) -> Tuple[List[ProduceMeasurement], np.ndarray, Dict[str, Any]]:
    """Segment produce and back-project contour dimensions to real-world mm/mm^2."""
    mask, used_method = segment_produce(bgr, method=method, min_area_px=min_area_px)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Sort contours left-to-right for deterministic indexing
    valid_cnts = [c for c in contours if cv2.contourArea(c) >= min_area_px]
    valid_cnts.sort(key=lambda c: cv2.boundingRect(c)[0])

    h, w = bgr.shape[:2]
    measurements: List[ProduceMeasurement] = []

    for idx, cnt in enumerate(valid_cnts, start=1):
        area_px = float(cv2.contourArea(cnt))
        rect = cv2.minAreaRect(cnt)
        (_, _), (rw, rh), _ = rect
        major_px = max(rw, rh)
        minor_px = max(1.0, min(rw, rh))

        length_mm = major_px * mm_per_px
        width_mm = minor_px * mm_per_px
        area_mm2 = area_px * (mm_per_px ** 2)
        eq_diam_mm = 2.0 * np.sqrt(area_mm2 / np.pi) if area_mm2 > 0 else 0.0
        aspect = major_px / minor_px

        item_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(item_mask, [cnt], -1, 255, -1)
        grade, mh, ms, mv = classify_ripeness_hsv(bgr, item_mask)

        bx, by, bw, bh = cv2.boundingRect(cnt)
        measurements.append(
            ProduceMeasurement(
                item_index=idx,
                bbox=(int(bx), int(by), int(bw), int(bh)),
                length_mm=round(length_mm, 2),
                width_mm=round(width_mm, 2),
                equivalent_diameter_mm=round(eq_diam_mm, 2),
                area_mm2=round(area_mm2, 1),
                aspect_ratio=round(aspect, 2),
                ripeness_grade=grade,
                mean_hue=mh,
                mean_sat=ms,
                mean_val=mv,
                segmentation_method=used_method,
            )
        )

    summary = {
        "items_measured": len(measurements),
        "mm_per_px": round(mm_per_px, 5),
        "segmentation_method": used_method,
    }
    return measurements, mask, summary


def draw_measurement_overlay(
    bgr: np.ndarray,
    measurements: List[ProduceMeasurement],
    scale_source: str,
) -> np.ndarray:
    """Draw bounding boxes, dimensions in mm, and ripeness labels onto the image."""
    canvas = bgr.copy()
    for m in measurements:
        x, y, w, h = m.bbox
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (40, 210, 60), 2)
        label = f"#{m.item_index} {m.length_mm:.1f}x{m.width_mm:.1f}mm ({m.ripeness_grade})"
        cv2.putText(
            canvas,
            label,
            (max(6, x), max(22, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    banner = f"Items: {len(measurements)} | Scale: {scale_source}"
    cv2.rectangle(canvas, (10, 10), (540, 46), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        banner,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas
