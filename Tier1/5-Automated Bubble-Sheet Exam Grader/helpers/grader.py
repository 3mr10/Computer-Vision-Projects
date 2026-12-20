from dataclasses import dataclass, asdict
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

# Default template geometry for a rectified 1200x1600 bubble sheet:
# - 4 corner fiducial markers near the outer border
# - 2 columns of questions (e.g., Q1-Q10 left, Q11-Q20 right), 5 choices (A-E)
DEFAULT_CONFIG: Dict[str, Any] = {
    "rectified_width": 1200,
    "rectified_height": 1600,
    "marker_margin_px": 70,
    "num_questions": 20,
    "options": ["A", "B", "C", "D", "E"],
    "columns": [
        {"start_q": 1, "end_q": 10, "x_start": 170, "x_step": 78, "y_start": 330, "y_step": 95},
        {"start_q": 11, "end_q": 20, "x_start": 700, "x_step": 78, "y_start": 330, "y_step": 95},
    ],
    "bubble_radius_px": 22,
    "sample_radius_px": 16,
    "fill_threshold": 0.75,
    "ambiguous_gap_threshold": 0.12,
    # "auto": find the bubbles in the image and build the grid from them (works for any
    # sheet whose bubbles form columns x rows x options). Falls back to the fixed
    # template coordinates above if the bubble count/shape is not what the config expects.
    # "template": always use the fixed coordinates above.
    "layout": "auto",
    # Bubble bounding-box size limits, as a fraction of the (rectified) image width.
    "bubble_min_frac": 0.027,
    "bubble_max_frac": 0.060,
    # Fraction of the detected bubble radius that is sampled for the fill ratio
    # (<1 so the printed ring is excluded).
    "inner_fraction": 0.60,
}


@dataclass
class QuestionResult:
    question: int
    correct_option: str
    selected_option: Optional[str]
    status: str  # "correct", "incorrect", "blank", "ambiguous"
    ratios: Dict[str, float]


@dataclass
class SheetGradingResult:
    student_id: str
    source_file: str
    correct: int
    total_questions: int
    score_percent: float
    blank_count: int
    ambiguous_count: int
    needs_manual_review: bool
    review_reasons: List[str]
    rectification_method: str
    questions: List[QuestionResult]


def load_answer_key(key_path: Path) -> Dict[int, str]:
    """Load a JSON answer key mapping question numbers (1..N) to option letters."""
    if not key_path.exists():
        raise FileNotFoundError(f"Answer key not found: {key_path}")
    raw = json.loads(key_path.read_text(encoding="utf-8"))
    key: Dict[int, str] = {}
    for k, v in raw.items():
        key[int(k)] = str(v).strip().upper()
    return key


def order_corner_markers(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # top-left
    rect[2] = pts[np.argmax(s)]  # bottom-right

    diff = np.diff(pts, axis=1).reshape(-1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left
    return rect


def detect_corner_markers(bgr_image: np.ndarray) -> Optional[np.ndarray]:
    """Detect 4 dark square/quad corner fiducial markers near the image corners."""
    h, w = bgr_image.shape[:2]
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    expected_corners = np.array(
        [[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32
    )

    candidates: List[Tuple[float, int, np.ndarray]] = []
    min_area = (w * h) * 0.0005
    max_area = (w * h) * 0.03

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        x, y, cw, ch = cv2.boundingRect(approx)
        aspect = cw / float(ch) if ch > 0 else 0.0
        if not (0.65 <= aspect <= 1.55):
            continue

        moments = cv2.moments(cnt)
        if moments["m00"] == 0:
            continue
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        center = np.array([cx, cy], dtype=np.float32)

        # Assign to nearest image quadrant
        q_idx = int(np.argmin(np.linalg.norm(expected_corners - center, axis=1)))
        dist_to_corner = float(np.linalg.norm(expected_corners[q_idx] - center))
        candidates.append((dist_to_corner, q_idx, center))

    if not candidates:
        return None

    best_per_quadrant: Dict[int, Tuple[float, np.ndarray]] = {}
    for dist, q_idx, center in candidates:
        if q_idx not in best_per_quadrant or dist < best_per_quadrant[q_idx][0]:
            best_per_quadrant[q_idx] = (dist, center)

    if len(best_per_quadrant) != 4:
        return None

    ordered = np.array([best_per_quadrant[i][1] for i in range(4)], dtype=np.float32)
    return order_corner_markers(ordered)


def rectify_sheet(
    bgr_image: np.ndarray,
    config: Dict[str, Any] = DEFAULT_CONFIG,
) -> Tuple[np.ndarray, str]:
    """Rectify the sheet using 4 corner markers via homography (with fallback if missing)."""
    out_w = int(config["rectified_width"])
    out_h = int(config["rectified_height"])
    margin = int(config["marker_margin_px"])

    src_pts = detect_corner_markers(bgr_image)
    if src_pts is None:
        # No fiducials: do NOT stretch to the template aspect ratio (that distorts the
        # sheet). Scale uniformly to the template width; grade_sheet decides what to do next.
        scale = out_w / float(bgr_image.shape[1])
        resized = cv2.resize(
            bgr_image,
            (out_w, int(round(bgr_image.shape[0] * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
        return resized, "no_markers_scaled"

    dst_pts = np.array(
        [
            [margin, margin],
            [out_w - margin, margin],
            [out_w - margin, out_h - margin],
            [margin, out_h - margin],
        ],
        dtype=np.float32,
    )
    H, _ = cv2.findHomography(src_pts, dst_pts, method=cv2.RANSAC)
    if H is None:
        resized = cv2.resize(bgr_image, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        return resized, "fallback_resize_homography_failed"

    warped = cv2.warpPerspective(bgr_image, H, (out_w, out_h))
    return warped, "homography_4_markers"


def compute_bubble_fill_ratio(
    binary_inv: np.ndarray,
    cx: int,
    cy: int,
    sample_radius: int,
) -> float:
    """Compute fraction of dark (filled) pixels inside a circular bubble ROI."""
    h, w = binary_inv.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), sample_radius, 255, -1)

    roi_mask = mask > 0
    total_px = int(np.count_nonzero(roi_mask))
    if total_px == 0:
        return 0.0

    filled_px = int(np.count_nonzero(binary_inv[roi_mask]))
    return filled_px / float(total_px)


def binarize_dark(gray: np.ndarray) -> np.ndarray:
    """Return a 0/255 mask of dark ink (255 = dark), robust to uneven lighting.

    The background is estimated with a large morphological closing and divided out,
    then Otsu is applied. (A small adaptive-threshold window hollows out solid filled
    bubbles, which is why filled answers used to read as blank.)
    """
    h, w = gray.shape[:2]
    k = max(15, (min(h, w) // 20) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    background = np.maximum(background, 1)
    norm = np.clip(gray.astype(np.float32) / background.astype(np.float32) * 255.0, 0, 255).astype(np.uint8)
    norm = cv2.GaussianBlur(norm, (3, 3), 0)
    _, dark = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return dark


def detect_bubbles(
    dark: np.ndarray,
    config: Dict[str, Any] = DEFAULT_CONFIG,
) -> List[Tuple[float, float, float]]:
    """Find bubble-sized blobs (hollow rings or filled discs). Returns (cx, cy, radius)."""
    h, w = dark.shape[:2]
    lo = float(config.get("bubble_min_frac", 0.027)) * w
    hi = float(config.get("bubble_max_frac", 0.060)) * w
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found: List[Tuple[float, float, float]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if not (lo <= bw <= hi and lo <= bh <= hi):
            continue
        if not (0.8 <= bw / float(bh) <= 1.25):
            continue
        found.append((x + bw / 2.0, y + bh / 2.0, (bw + bh) / 4.0))
    return found


def layout_from_detections(
    bubbles: List[Tuple[float, float, float]],
    config: Dict[str, Any] = DEFAULT_CONFIG,
) -> Optional[Tuple[Dict[int, Dict[str, Tuple[int, int]]], float]]:
    """Group detected bubbles into {question: {option: (x, y)}} using the config's shape.

    Columns are split at the largest horizontal gaps, rows at the largest vertical gaps
    inside each column, so small skews/shifts between blocks do not matter.
    Returns (coords, median_radius) or None if the detections do not fit the config.
    """
    options: List[str] = config["options"]
    cols_cfg = config["columns"]
    n_opt = len(options)
    n_cols = len(cols_cfg)
    expected = sum(int(c["end_q"]) - int(c["start_q"]) + 1 for c in cols_cfg) * n_opt
    if len(bubbles) != expected:
        return None

    pts = sorted(bubbles, key=lambda b: b[0])
    xs = [p[0] for p in pts]
    gaps = sorted(range(len(xs) - 1), key=lambda i: xs[i + 1] - xs[i], reverse=True)[: n_cols - 1]
    cuts = sorted(gaps)
    groups: List[List[Tuple[float, float, float]]] = []
    prev = 0
    for c in cuts:
        groups.append(pts[prev : c + 1])
        prev = c + 1
    groups.append(pts[prev:])
    if len(groups) != n_cols:
        return None

    coords: Dict[int, Dict[str, Tuple[int, int]]] = {}
    for col_cfg, grp in zip(cols_cfg, groups):
        n_rows = int(col_cfg["end_q"]) - int(col_cfg["start_q"]) + 1
        if len(grp) != n_rows * n_opt:
            return None
        grp = sorted(grp, key=lambda b: b[1])
        ys = [p[1] for p in grp]
        rcuts = sorted(sorted(range(len(ys) - 1), key=lambda i: ys[i + 1] - ys[i], reverse=True)[: n_rows - 1])
        rows: List[List[Tuple[float, float, float]]] = []
        prev = 0
        for c in rcuts:
            rows.append(grp[prev : c + 1])
            prev = c + 1
        rows.append(grp[prev:])
        if len(rows) != n_rows or any(len(r) != n_opt for r in rows):
            return None
        for offset, row in enumerate(rows):
            row = sorted(row, key=lambda b: b[0])
            coords[int(col_cfg["start_q"]) + offset] = {
                opt: (int(round(b[0])), int(round(b[1]))) for opt, b in zip(options, row)
            }
    radius = float(np.median([b[2] for b in bubbles]))
    return coords, radius


def get_bubble_coordinates(config: Dict[str, Any] = DEFAULT_CONFIG) -> Dict[int, Dict[str, Tuple[int, int]]]:
    """Return (x, y) center coordinates for every question and option."""
    coords: Dict[int, Dict[str, Tuple[int, int]]] = {}
    options: List[str] = config["options"]

    for col in config["columns"]:
        start_q = int(col["start_q"])
        end_q = int(col["end_q"])
        x_start = int(col["x_start"])
        x_step = int(col["x_step"])
        y_start = int(col["y_start"])
        y_step = int(col["y_step"])

        for offset, q_num in enumerate(range(start_q, end_q + 1)):
            cy = y_start + offset * y_step
            q_map: Dict[str, Tuple[int, int]] = {}
            for opt_idx, opt_label in enumerate(options):
                cx = x_start + opt_idx * x_step
                q_map[opt_label] = (cx, cy)
            coords[q_num] = q_map
    return coords


def grade_sheet(
    bgr_image: np.ndarray,
    answer_key: Dict[int, str],
    student_id: str,
    source_file: str,
    config: Dict[str, Any] = DEFAULT_CONFIG,
) -> Tuple[SheetGradingResult, np.ndarray]:
    """Full pipeline: rectify -> illumination-normalised threshold -> bubble layout -> score + review."""
    rectified, method = rectify_sheet(bgr_image, config=config)
    gray = cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)
    dark = binarize_dark(gray)

    review_reasons: List[str] = []
    coords: Optional[Dict[int, Dict[str, Tuple[int, int]]]] = None
    sample_r = int(config["sample_radius_px"])
    draw_r = int(config["bubble_radius_px"])
    layout_used = "template"

    if str(config.get("layout", "auto")) == "auto":
        detected = detect_bubbles(dark, config=config)
        layout = layout_from_detections(detected, config=config)
        if layout is not None:
            coords, radius = layout
            sample_r = max(3, int(round(radius * float(config.get("inner_fraction", 0.6)))))
            draw_r = int(round(radius))
            layout_used = "auto"
        else:
            expected = sum(int(c["end_q"]) - int(c["start_q"]) + 1 for c in config["columns"]) * len(config["options"])
            review_reasons.append(f"auto_layout_failed:found_{len(detected)}_bubbles_expected_{expected}")

    if coords is None:
        # Fixed-template fallback needs the canonical frame; a stretched resize is the last resort.
        if method == "no_markers_scaled":
            rectified = cv2.resize(
                rectified,
                (int(config["rectified_width"]), int(config["rectified_height"])),
                interpolation=cv2.INTER_CUBIC,
            )
            method = "fallback_resize_no_markers"
            dark = binarize_dark(cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY))
        coords = get_bubble_coordinates(config=config)
        if method != "homography_4_markers":
            review_reasons.append(f"rectification_fallback:{method}")
    method = f"{method}+{layout_used}_layout"

    bad_key = sorted({v for v in answer_key.values() if v not in config["options"]})
    if bad_key:
        review_reasons.append(f"answer_key_options_not_on_sheet:{bad_key}")

    cleaned = dark
    fill_thresh = float(config["fill_threshold"])
    amb_gap = float(config["ambiguous_gap_threshold"])

    questions: List[QuestionResult] = []
    correct_count = 0
    blank_count = 0
    ambiguous_count = 0

    for q_num in sorted(answer_key.keys()):
        correct_opt = answer_key[q_num]
        q_coords = coords.get(q_num, {})

        ratios: Dict[str, float] = {}
        for opt, (cx, cy) in q_coords.items():
            ratios[opt] = round(compute_bubble_fill_ratio(cleaned, cx, cy, sample_r), 3)

        sorted_opts = sorted(ratios.items(), key=lambda kv: kv[1], reverse=True)
        top_opt, top_ratio = sorted_opts[0] if sorted_opts else ("", 0.0)
        second_ratio = sorted_opts[1][1] if len(sorted_opts) > 1 else 0.0

        above_thresh = [opt for opt, r in sorted_opts if r >= fill_thresh]

        if len(above_thresh) == 0:
            status = "blank"
            selected = None
            blank_count += 1
        elif len(above_thresh) > 1 or (top_ratio - second_ratio) < amb_gap:
            status = "ambiguous"
            selected = "/".join(above_thresh) if len(above_thresh) > 1 else f"{top_opt}?"
            ambiguous_count += 1
            review_reasons.append(f"Q{q_num}_ambiguous({ratios})")
        else:
            selected = top_opt
            if selected == correct_opt:
                status = "correct"
                correct_count += 1
            else:
                status = "incorrect"

        questions.append(
            QuestionResult(
                question=q_num,
                correct_option=correct_opt,
                selected_option=selected,
                status=status,
                ratios=ratios,
            )
        )

    total_q = len(questions)
    score_pct = round((correct_count / total_q) * 100.0, 2) if total_q > 0 else 0.0
    needs_review = len(review_reasons) > 0

    result = SheetGradingResult(
        student_id=student_id,
        source_file=source_file,
        correct=correct_count,
        total_questions=total_q,
        score_percent=score_pct,
        blank_count=blank_count,
        ambiguous_count=ambiguous_count,
        needs_manual_review=needs_review,
        review_reasons=review_reasons,
        rectification_method=method,
        questions=questions,
    )

    annotated = draw_graded_sheet(rectified, result, coords, config=config, radius=draw_r)
    return result, annotated


def draw_graded_sheet(
    rectified_bgr: np.ndarray,
    result: SheetGradingResult,
    coords: Dict[int, Dict[str, Tuple[int, int]]],
    config: Dict[str, Any] = DEFAULT_CONFIG,
    radius: Optional[int] = None,
) -> np.ndarray:
    """Draw color-coded grading rings and a score/review banner onto the rectified sheet."""
    bar_h = 75
    canvas = cv2.copyMakeBorder(rectified_bgr, bar_h, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    r_draw = int(radius) if radius else int(config["bubble_radius_px"])

    q_map = {q.question: q for q in result.questions}
    for q_num, opt_coords in coords.items():
        q_res = q_map.get(q_num)
        if q_res is None:
            continue
        for opt, (cx, cy) in opt_coords.items():
            cy += bar_h
            if opt == q_res.correct_option and q_res.status != "correct":
                # Show expected key in blue
                cv2.circle(canvas, (cx, cy), r_draw, (255, 140, 0), 3)
            if q_res.selected_option and opt in q_res.selected_option:
                if q_res.status == "correct":
                    color = (40, 190, 40)
                elif q_res.status == "ambiguous":
                    color = (0, 200, 255)
                else:
                    color = (40, 40, 230)
                cv2.circle(canvas, (cx, cy), r_draw, color, 3)

    banner_color = (0, 140, 220) if result.needs_manual_review else (30, 120, 30)
    status_txt = "REVIEW" if result.needs_manual_review else "OK"
    banner = (
        f"{result.student_id} | {result.correct}/{result.total_questions} "
        f"({result.score_percent:.1f}%) | Blank:{result.blank_count} Amb:{result.ambiguous_count} | {status_txt}"
    )
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], bar_h - 5), banner_color, -1)
    cv2.putText(
        canvas,
        banner,
        (15, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def compute_item_analysis(
    results: List[SheetGradingResult],
    answer_key: Dict[int, str],
) -> List[Dict[str, Any]]:
    """Compute per-question facility index (proportion of students answering correctly)."""
    n_sheets = len(results)
    rows: List[Dict[str, Any]] = []

    for q_num in sorted(answer_key.keys()):
        correct_opt = answer_key[q_num]
        num_correct = 0
        blank_cnt = 0
        amb_cnt = 0

        for res in results:
            q_lookup = {q.question: q for q in res.questions}
            q_res = q_lookup.get(q_num)
            if q_res is None:
                continue
            if q_res.status == "correct":
                num_correct += 1
            elif q_res.status == "blank":
                blank_cnt += 1
            elif q_res.status == "ambiguous":
                amb_cnt += 1

        facility = round(num_correct / n_sheets, 3) if n_sheets > 0 else 0.0
        if facility >= 0.80:
            band = "easy"
        elif facility >= 0.35:
            band = "moderate"
        else:
            band = "hard"

        rows.append(
            {
                "question": q_num,
                "correct_option": correct_opt,
                "num_graded": n_sheets,
                "num_correct": num_correct,
                "facility_index": facility,
                "difficulty_band": band,
                "blank_count": blank_cnt,
                "ambiguous_count": amb_cnt,
            }
        )
    return rows


def results_to_review_queue(results: List[SheetGradingResult]) -> List[Dict[str, Any]]:
    """Extract sheets flagged for manual review (ambiguous/multiple marks or rectification issues)."""
    queue: List[Dict[str, Any]] = []
    for res in results:
        if res.needs_manual_review:
            queue.append(
                {
                    "student_id": res.student_id,
                    "source_file": res.source_file,
                    "score_percent": res.score_percent,
                    "ambiguous_count": res.ambiguous_count,
                    "blank_count": res.blank_count,
                    "rectification_method": res.rectification_method,
                    "review_reasons": res.review_reasons,
                }
            )
    return queue
