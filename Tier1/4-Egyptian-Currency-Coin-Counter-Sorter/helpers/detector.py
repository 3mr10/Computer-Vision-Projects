from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

# Reference approximate diameters (mm) for circulating Egyptian coins:
# - 25 piastres (0.25 EGP): ~21.0 mm
# - 50 piastres (0.50 EGP): ~23.0 mm
# - 1 pound (1.00 EGP): ~25.0 mm
# Note: Adjust if your reference object is a ruler/card/known coin with exact mm.
COIN_SPECS_MM: List[Tuple[str, float, float]] = [
    ("0.25_EGP", 21.0, 0.25),
    ("0.50_EGP", 23.0, 0.50),
    ("1.00_EGP", 25.0, 1.00),
]

EGYPTIAN_DENOMINATIONS_EGP: Dict[str, float] = {
    "0.25_EGP": 0.25,
    "0.50_EGP": 0.50,
    "1.00_EGP": 1.00,
    "unknown": 0.0,
}


@dataclass
class CoinDetection:
    index: int
    x: int
    y: int
    radius_px: float
    estimated_diameter_mm: Optional[float]
    denomination: str
    value_egp: float
    gold_ratio: float
    color_hint: str


def _compute_gold_ratio(bgr: np.ndarray, x: int, y: int, radius: float) -> float:
    """Estimate fraction of pixels inside the coin that look brass/gold-toned in HSV."""
    h, w = bgr.shape[:2]
    r_inner = max(4, int(round(radius * 0.65)))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (x, y), r_inner, 255, -1)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    pixels = hsv[mask == 255]
    if len(pixels) == 0:
        return 0.0

    hue = pixels[:, 0]
    sat = pixels[:, 1]
    val = pixels[:, 2]

    # OpenCV Hue is [0, 179]; brass/gold sits roughly around H=[14, 34] with moderate saturation.
    gold_mask = (hue >= 14) & (hue <= 34) & (sat >= 45) & (val >= 60)
    return float(np.mean(gold_mask))


def _classify_by_diameter(
    diameter_mm: Optional[float],
    gold_ratio: float,
    use_color_check: bool,
    tolerance_mm: float = 1.25,
) -> Tuple[str, float, str]:
    """Map calibrated diameter (and optional color check) to an Egyptian coin denomination."""
    if gold_ratio >= 0.45:
        color_hint = "gold/brass"
    elif gold_ratio >= 0.18:
        color_hint = "bicolor/mixed"
    else:
        color_hint = "silver/nickel"

    if diameter_mm is None:
        return "unknown", 0.0, color_hint

    best_label = "unknown"
    best_value = 0.0
    best_diff = float("inf")

    for label, spec_mm, value in COIN_SPECS_MM:
        diff = abs(diameter_mm - spec_mm)
        if diff < best_diff:
            best_diff = diff
            best_label = label
            best_value = value

    if best_diff > tolerance_mm:
        return "unknown", 0.0, color_hint

    # Stretch goal: simple color check to disambiguate 0.50 EGP vs 1.00 EGP when sizes are close.
    if use_color_check and best_label in {"0.50_EGP", "1.00_EGP"}:
        if color_hint == "gold/brass" and best_label == "1.00_EGP" and best_diff > 0.6:
            return "0.50_EGP", 0.50, color_hint
        if color_hint == "silver/nickel" and best_label == "0.50_EGP" and best_diff > 0.6:
            return "1.00_EGP", 1.00, color_hint

    return best_label, best_value, color_hint


def analyze_coins(
    bgr_image: np.ndarray,
    blur_ksize: int = 9,
    dp: float = 1.2,
    min_dist: int = 45,
    param1: int = 120,
    param2: int = 35,
    min_radius: int = 20,
    max_radius: int = 140,
    ref_diameter_mm: Optional[float] = None,
    ref_radius_px: Optional[float] = None,
    use_color_check: bool = True,
) -> Tuple[List[CoinDetection], Dict[str, Any]]:
    """Run Gaussian blur -> HoughCircles -> calibration -> denomination binning & total."""
    if blur_ksize % 2 == 0:
        blur_ksize += 1

    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=dp,
        minDist=min_dist,
        param1=param1,
        param2=param2,
        minRadius=min_radius,
        maxRadius=max_radius,
    )

    raw_circles: List[Tuple[int, int, float]] = []
    if circles is not None:
        for x, y, r in circles[0]:
            raw_circles.append((int(round(x)), int(round(y)), float(r)))

    # Determine mm-per-pixel scale from explicit reference or largest detected circle fallback.
    mm_per_px: Optional[float] = None
    calibration_source = "uncalibrated"
    if ref_diameter_mm and ref_diameter_mm > 0:
        if ref_radius_px and ref_radius_px > 0:
            mm_per_px = ref_diameter_mm / (2.0 * ref_radius_px)
            calibration_source = f"manual_ref({ref_diameter_mm}mm / {2*ref_radius_px:.1f}px)"
        elif raw_circles:
            max_r = max(c[2] for c in raw_circles)
            mm_per_px = ref_diameter_mm / (2.0 * max_r)
            calibration_source = f"largest_circle_ref({ref_diameter_mm}mm / {2*max_r:.1f}px)"

    detections: List[CoinDetection] = []
    counts: Dict[str, int] = {k: 0 for k in EGYPTIAN_DENOMINATIONS_EGP}
    total_egp = 0.0

    for idx, (x, y, r) in enumerate(raw_circles, start=1):
        est_mm = (2.0 * r * mm_per_px) if mm_per_px is not None else None
        gold_ratio = _compute_gold_ratio(bgr_image, x, y, r)
        denom, value, color_hint = _classify_by_diameter(
            est_mm,
            gold_ratio=gold_ratio,
            use_color_check=use_color_check,
        )
        counts[denom] = counts.get(denom, 0) + 1
        total_egp += value

        detections.append(
            CoinDetection(
                index=idx,
                x=x,
                y=y,
                radius_px=round(r, 2),
                estimated_diameter_mm=round(est_mm, 2) if est_mm is not None else None,
                denomination=denom,
                value_egp=value,
                gold_ratio=round(gold_ratio, 3),
                color_hint=color_hint,
            )
        )

    summary: Dict[str, Any] = {
        "total_coins_detected": len(detections),
        "total_value_egp": round(total_egp, 2),
        "calibration_source": calibration_source,
        "mm_per_px": round(mm_per_px, 5) if mm_per_px is not None else None,
        "color_check_enabled": use_color_check,
        "counts_by_denomination": counts,
        "detections": [asdict(d) for d in detections],
    }
    return detections, summary


def draw_detections(bgr_image: np.ndarray, detections: List[CoinDetection], total_egp: float) -> np.ndarray:
    """Draw circles, labels, and a summary banner onto a copy of the input image."""
    canvas = bgr_image.copy()

    color_map = {
        "0.25_EGP": (255, 180, 0),    # cyan-blue
        "0.50_EGP": (0, 215, 255),    # gold/amber
        "1.00_EGP": (60, 200, 60),    # green
        "unknown": (0, 80, 255),      # red
    }

    for det in detections:
        color = color_map.get(det.denomination, (200, 200, 200))
        center = (det.x, det.y)
        r_int = int(round(det.radius_px))
        cv2.circle(canvas, center, r_int, color, 2)
        cv2.circle(canvas, center, 3, color, -1)

        label = f"#{det.index} {det.denomination}"
        if det.estimated_diameter_mm is not None:
            label += f" ({det.estimated_diameter_mm:.1f}mm)"

        cv2.putText(
            canvas,
            label,
            (max(5, det.x - r_int), max(20, det.y - r_int - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            2,
            cv2.LINE_AA,
        )

    banner = f"Coins: {len(detections)} | Total: {total_egp:.2f} EGP"
    cv2.rectangle(canvas, (10, 10), (420, 48), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        banner,
        (20, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas
