from pathlib import Path
from typing import Tuple
import cv2
import numpy as np


def load_rgb_image(path: Path, size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    """Load an image as resized RGB uint8."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to read image: {path}")
    resized = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def extract_color_texture_features(rgb: np.ndarray) -> np.ndarray:
    """Extract HSV color histograms + gradient/Laplacian texture descriptors (Week 11 baseline)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    # HSV histograms (compact, lighting-aware)
    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
    h_hist = h_hist / (np.sum(h_hist) + 1e-6)
    s_hist = s_hist / (np.sum(s_hist) + 1e-6)
    v_hist = v_hist / (np.sum(v_hist) + 1e-6)

    # Texture descriptors: grayscale gradient magnitude histogram + Laplacian variance
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    g_hist, _ = np.histogram(np.clip(grad_mag, 0, 255), bins=16, range=(0, 255))
    g_hist = g_hist.astype(np.float32) / (np.sum(g_hist) + 1e-6)

    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    lap_stats = np.array([float(np.mean(np.abs(lap))), float(np.std(lap))], dtype=np.float32)

    feat = np.concatenate([h_hist, s_hist, v_hist, g_hist, lap_stats]).astype(np.float32)
    return feat
