from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np


@dataclass
class BayOccupancyState:
    bay_id: str
    polygon: np.ndarray
    occupied: bool
    contrast_cv: float   # std/mean of brightness inside the bay (exposure-independent)
    grad_density: float  # mean gradient magnitude / mean brightness inside the bay
    confidence: float


class ParkingOccupancyTracker:
    """Per-bay texture classifier with temporal smoothing."""

    def __init__(
        self,
        bays_config: List[Dict[str, Any]],
        history_len: int = 8,
        cv_threshold: float = 0.15,
        grad_threshold: float = 0.30,
        smoothing_ratio: float = 0.60,
        inner_shrink: float = 0.25,
    ) -> None:
        self.bays: List[Tuple[str, np.ndarray]] = []
        for bay in bays_config:
            bay_id = str(bay["id"])
            poly = np.array(bay["polygon"], dtype=np.int32).reshape((-1, 1, 2))
            self.bays.append((bay_id, poly))

        self.history_len = max(1, history_len)
        self.cv_threshold = cv_threshold
        self.grad_threshold = grad_threshold
        self.smoothing_ratio = smoothing_ratio
        self.inner_shrink = inner_shrink
        self._masks: Dict[str, np.ndarray] = {}
        self._mask_shape: Tuple[int, int] = (0, 0)
        self._buffers: Dict[str, deque] = {
            bay_id: deque(maxlen=self.history_len) for bay_id, _ in self.bays
        }

    def _build_masks(self, shape: Tuple[int, int]) -> None:
        self._masks = {}
        for bay_id, poly in self.bays:
            pts = poly.reshape(-1, 2).astype(np.float32)
            centre = pts.mean(axis=0)
            inner = (centre + (pts - centre) * (1.0 - self.inner_shrink)).astype(np.int32)
            mask = np.zeros(shape, dtype=np.uint8)
            cv2.fillPoly(mask, [inner.reshape(-1, 1, 2)], 255)
            self._masks[bay_id] = mask > 0
        self._mask_shape = shape

    def update(self, frame_bgr: np.ndarray) -> List[BayOccupancyState]:
        h, w = frame_bgr.shape[:2]
        if self._mask_shape != (h, w):
            self._build_masks((h, w))

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        grad = cv2.magnitude(gx, gy)

        states: List[BayOccupancyState] = []
        for bay_id, poly in self.bays:
            roi = self._masks[bay_id]
            if not roi.any():
                continue
            vals = gray[roi]
            mean = float(vals.mean())
            if mean < 1.0:
                continue
            contrast_cv = float(vals.std()) / mean
            grad_density = float(grad[roi].mean()) / mean

            raw_occ = (contrast_cv >= self.cv_threshold) and (grad_density >= self.grad_threshold)
            buf = self._buffers[bay_id]
            buf.append(1 if raw_occ else 0)

            smooth_ratio = sum(buf) / float(len(buf))
            smoothed_occ = smooth_ratio >= self.smoothing_ratio
            confidence = smooth_ratio if smoothed_occ else (1.0 - smooth_ratio)

            states.append(
                BayOccupancyState(
                    bay_id=bay_id,
                    polygon=poly,
                    occupied=smoothed_occ,
                    contrast_cv=round(contrast_cv, 4),
                    grad_density=round(grad_density, 4),
                    confidence=round(confidence, 3),
                )
            )
        return states


def _short_bay_tag(bay_id: str) -> str:
    if bay_id.upper().startswith("BAY-"):
        return "B" + bay_id.split("-", 1)[1]
    return bay_id


def draw_parking_overlay(
    frame_bgr: np.ndarray,
    states: List[BayOccupancyState],
    timestamp_sec: float,
    stagger_labels: bool = True,
) -> np.ndarray:
    """Draw bay polygons, non-overlapping compact labels, and summary banner."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    occupied_count = sum(1 for s in states if s.occupied)
    total_bays = len(states)

    overlay = canvas.copy()
    for st in states:
        color = (45, 55, 220) if st.occupied else (45, 190, 60)
        cv2.fillPoly(overlay, [st.polygon], color)
    cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0, canvas)

    for idx, st in enumerate(states):
        color = (45, 55, 220) if st.occupied else (45, 190, 60)
        cv2.polylines(canvas, [st.polygon], True, color, 2)

        pts = st.polygon.reshape(-1, 2)
        cx = int(np.mean(pts[:, 0]))
        min_y = int(np.min(pts[:, 1]))
        max_y = int(np.max(pts[:, 1]))
        cy = int(np.mean(pts[:, 1]))

        status = "OCC" if st.occupied else "FREE"
        label = f"{_short_bay_tag(st.bay_id)}:{status}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.38
        thickness = 1
        (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)

        x0 = max(4, min(w - tw - 8, cx - tw // 2))
        if stagger_labels:
            y0 = (min_y - 8) if (idx % 2 == 0) else (max_y + th + 8)
            if y0 - th < 56:
                y0 = max_y + th + 8
            if y0 >= h - 6:
                y0 = cy + th // 2
        else:
            y0 = cy + th // 2

        cv2.rectangle(canvas, (x0 - 3, y0 - th - 3), (x0 + tw + 3, y0 + 3), (20, 20, 20), -1)
        cv2.putText(canvas, label, (x0, y0), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

    banner = f"Occupied: {occupied_count}/{total_bays} | t={timestamp_sec:.1f}s"
    cv2.rectangle(canvas, (12, 12), (410, 50), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        banner,
        (22, 39),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas