from pathlib import Path
from typing import Dict, List, Optional
import cv2
import numpy as np


def list_sample_bayer_files(samples_dir: Path) -> List[Path]:
    if not samples_dir.exists() or not samples_dir.is_dir():
        return []
    return sorted(
        p for p in samples_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".npy"
    )


def load_reference_jpeg(jpeg_path: Optional[Path]) -> Optional[np.ndarray]:
    if jpeg_path is None or not jpeg_path.exists():
        return None
    bgr = cv2.imread(str(jpeg_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def build_comparison_panel(
    isp_rgb: np.ndarray,
    phone_jpeg_rgb: np.ndarray,
    left_label: str = "Mini-ISP Output",
    right_label: str = "Phone JPEG",
) -> np.ndarray:
    """Create a side-by-side RGB comparison panel with labels."""
    h, w, _ = isp_rgb.shape
    if phone_jpeg_rgb.ndim == 2:
        phone_jpeg_rgb = cv2.cvtColor(phone_jpeg_rgb, cv2.COLOR_GRAY2RGB)
    elif phone_jpeg_rgb.shape[2] == 4:
        phone_jpeg_rgb = cv2.cvtColor(phone_jpeg_rgb, cv2.COLOR_RGBA2RGB)
    resized_jpeg = cv2.resize(phone_jpeg_rgb, (w, h), interpolation=cv2.INTER_AREA)

    gap = 12
    panel = np.full((h + 44, w * 2 + gap, 3), 24, dtype=np.uint8)
    panel[44 : 44 + h, 0:w] = isp_rgb
    panel[44 : 44 + h, w + gap : w * 2 + gap] = resized_jpeg

    cv2.putText(panel, left_label, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
    cv2.putText(panel, right_label, (w + gap + 14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
    return panel


def save_stage_outputs(
    output_dir: Path,
    stages: Dict[str, np.ndarray],
    comparison_rgb: Optional[np.ndarray] = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rgb in stages.items():
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_dir / f"{name}.png"), bgr)
    if comparison_rgb is not None:
        bgr = cv2.cvtColor(comparison_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_dir / "isp_vs_phone_jpeg.png"), bgr)
