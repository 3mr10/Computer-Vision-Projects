from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Tuple
import cv2
import numpy as np

BayerPattern = Literal["RGGB", "BGGR", "GBRG", "GRBG"]

STAGE_ORDER = [
    "0_raw_bayer",
    "1_black_level",
    "2_demosaic",
    "3_white_balance",
    "4_gamma",
]


@dataclass
class ISPConfig:
    pattern: BayerPattern = "RGGB"
    bit_depth: int = 12
    black_level: float = 64.0
    wb_gains: Tuple[float, float, float] = (1.65, 1.0, 1.35)
    gamma: float = 2.2
    auto_wb: bool = False


@dataclass
class ISPStageResult:
    stages: Dict[str, np.ndarray]
    applied_wb_gains: Tuple[float, float, float]
    pattern: BayerPattern
    bit_depth: int


def _pattern_to_cv_code(pattern: BayerPattern) -> int:
    mapping = {
        "RGGB": cv2.COLOR_BayerRG2RGB,
        "BGGR": cv2.COLOR_BayerBG2RGB,
        "GBRG": cv2.COLOR_BayerGB2RGB,
        "GRBG": cv2.COLOR_BayerGR2RGB,
    }
    if pattern not in mapping:
        raise ValueError(f"Unsupported Bayer pattern: {pattern}")
    return mapping[pattern]


def simulate_bayer_from_rgb(
    rgb: np.ndarray,
    pattern: BayerPattern = "RGGB",
    bit_depth: int = 12,
    black_level: float = 64.0,
    noise_std: float = 1.5,
) -> np.ndarray:
    max_val = float((1 << bit_depth) - 1)
    rgb_norm = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    linear_rgb = np.power(rgb_norm, 2.2)

    h, w, _ = linear_rgb.shape
    h -= h % 2
    w -= w % 2
    linear_rgb = linear_rgb[:h, :w]
    bayer = np.zeros((h, w), dtype=np.float32)

    if pattern == "RGGB":
        bayer[0::2, 0::2] = linear_rgb[0::2, 0::2, 0]
        bayer[0::2, 1::2] = linear_rgb[0::2, 1::2, 1]
        bayer[1::2, 0::2] = linear_rgb[1::2, 0::2, 1]
        bayer[1::2, 1::2] = linear_rgb[1::2, 1::2, 2]
    elif pattern == "BGGR":
        bayer[0::2, 0::2] = linear_rgb[0::2, 0::2, 2]
        bayer[0::2, 1::2] = linear_rgb[0::2, 1::2, 1]
        bayer[1::2, 0::2] = linear_rgb[1::2, 0::2, 1]
        bayer[1::2, 1::2] = linear_rgb[1::2, 1::2, 0]
    elif pattern == "GBRG":
        bayer[0::2, 0::2] = linear_rgb[0::2, 0::2, 1]
        bayer[0::2, 1::2] = linear_rgb[0::2, 1::2, 2]
        bayer[1::2, 0::2] = linear_rgb[1::2, 0::2, 0]
        bayer[1::2, 1::2] = linear_rgb[1::2, 1::2, 1]
    elif pattern == "GRBG":
        bayer[0::2, 0::2] = linear_rgb[0::2, 0::2, 1]
        bayer[0::2, 1::2] = linear_rgb[0::2, 1::2, 0]
        bayer[1::2, 0::2] = linear_rgb[1::2, 0::2, 2]
        bayer[1::2, 1::2] = linear_rgb[1::2, 1::2, 1]
    else:
        raise ValueError(f"Unsupported Bayer pattern: {pattern}")

    usable_range = max(1.0, max_val - black_level)
    raw = black_level + bayer * usable_range
    if noise_std > 0:
        rng = np.random.default_rng(42)
        raw = raw + rng.normal(0.0, noise_std, size=raw.shape).astype(np.float32)

    return np.clip(np.round(raw), 0, max_val).astype(np.uint16)


def apply_black_level(raw_bayer: np.ndarray, black_level: float = 64.0, bit_depth: int = 12) -> np.ndarray:
    max_val = float((1 << bit_depth) - 1)
    denom = max(1.0, max_val - float(black_level))
    corrected = (raw_bayer.astype(np.float32) - float(black_level)) / denom
    return np.clip(corrected, 0.0, 1.0)


def demosaic_bayer(linear_bayer: np.ndarray, pattern: BayerPattern = "RGGB") -> np.ndarray:
    code = _pattern_to_cv_code(pattern)
    scaled = np.clip(linear_bayer * 65535.0, 0, 65535).astype(np.uint16)
    rgb_16 = cv2.cvtColor(scaled, code)
    return np.clip(rgb_16.astype(np.float32) / 65535.0, 0.0, 1.0)


def estimate_gray_world_gains(rgb: np.ndarray) -> Tuple[float, float, float]:
    means = rgb.reshape(-1, 3).mean(axis=0)
    g_mean = max(float(means[1]), 1e-6)
    r_gain = float(np.clip(g_mean / max(float(means[0]), 1e-6), 0.5, 3.0))
    b_gain = float(np.clip(g_mean / max(float(means[2]), 1e-6), 0.5, 3.0))
    return (round(r_gain, 3), 1.0, round(b_gain, 3))


def apply_white_balance(rgb: np.ndarray, gains: Tuple[float, float, float] = (1.65, 1.0, 1.35)) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    out[:, :, 0] *= float(gains[0])
    out[:, :, 1] *= float(gains[1])
    out[:, :, 2] *= float(gains[2])
    return np.clip(out, 0.0, 1.0)


def apply_gamma(rgb: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    inv_gamma = 1.0 / max(float(gamma), 1e-3)
    encoded = np.power(np.clip(rgb, 0.0, 1.0), inv_gamma)
    return np.clip(np.round(encoded * 255.0), 0, 255).astype(np.uint8)


def _bayer_preview_rgb(raw_bayer: np.ndarray, bit_depth: int = 12) -> np.ndarray:
    max_val = float((1 << bit_depth) - 1)
    gray = np.clip((raw_bayer.astype(np.float32) / max(1.0, max_val)) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def load_bayer_npy(npy_path: Path) -> np.ndarray:
    arr = np.load(str(npy_path), allow_pickle=False)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D Bayer array, got shape {arr.shape}")
    return arr.astype(np.uint16)


def run_isp_pipeline(raw_bayer: np.ndarray, config: ISPConfig) -> ISPStageResult:
    raw_preview = _bayer_preview_rgb(raw_bayer, bit_depth=config.bit_depth)
    linear_bayer = apply_black_level(raw_bayer, black_level=config.black_level, bit_depth=config.bit_depth)
    black_preview = _bayer_preview_rgb(
        np.clip(linear_bayer * ((1 << config.bit_depth) - 1), 0, (1 << config.bit_depth) - 1).astype(np.uint16),
        bit_depth=config.bit_depth,
    )
    demosaiced = demosaic_bayer(linear_bayer, pattern=config.pattern)
    demosaic_preview = apply_gamma(demosaiced, gamma=1.0)
    gains = estimate_gray_world_gains(demosaiced) if config.auto_wb else config.wb_gains
    balanced = apply_white_balance(demosaiced, gains=gains)
    wb_preview = apply_gamma(balanced, gamma=1.0)
    final_rgb = apply_gamma(balanced, gamma=config.gamma)

    stages = {
        "0_raw_bayer": raw_preview,
        "1_black_level": black_preview,
        "2_demosaic": demosaic_preview,
        "3_white_balance": wb_preview,
        "4_gamma": final_rgb,
    }
    return ISPStageResult(
        stages=stages,
        applied_wb_gains=gains,
        pattern=config.pattern,
        bit_depth=config.bit_depth,
    )
