from typing import Tuple
import cv2
import numpy as np


def gray_world_white_balance(bgr: np.ndarray) -> np.ndarray:
    """Simple Gray-World white balance to reduce harsh sun/shade color casts."""
    img = bgr.astype(np.float32)
    b_mean, g_mean, r_mean = cv2.mean(img)[:3]
    gray_mean = (b_mean + g_mean + r_mean) / 3.0

    eps = 1e-6
    img[:, :, 0] = np.clip(img[:, :, 0] * (gray_mean / (b_mean + eps)), 0, 255)
    img[:, :, 1] = np.clip(img[:, :, 1] * (gray_mean / (g_mean + eps)), 0, 255)
    img[:, :, 2] = np.clip(img[:, :, 2] * (gray_mean / (r_mean + eps)), 0, 255)
    return img.astype(np.uint8)


def apply_isp_correction(
    bgr: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid_size: Tuple[int, int] = (8, 8),
    sharpen_strength: float = 0.35,
) -> np.ndarray:
    """ISP-style cleanup: white balance -> LAB CLAHE local contrast -> subtle unsharp mask."""
    wb = gray_world_white_balance(bgr)

    # Denoise lightly while preserving text strokes
    denoised = cv2.bilateralFilter(wb, d=7, sigmaColor=40, sigmaSpace=40)

    # CLAHE on L channel in CIE LAB preserves chromaticity while lifting shadow text
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l_chan)
    enhanced = cv2.cvtColor(cv2.merge([l_eq, a_chan, b_chan]), cv2.COLOR_LAB2BGR)

    if sharpen_strength > 0:
        blur = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.2)
        enhanced = cv2.addWeighted(
            enhanced, 1.0 + sharpen_strength, blur, -sharpen_strength, 0
        )

    return enhanced
