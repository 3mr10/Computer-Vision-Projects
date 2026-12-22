from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional
import cv2
import numpy as np


@dataclass
class CalibrationData:
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    rms_error: Optional[float] = None


def load_calibration(calib_path: Optional[Path]) -> Optional[CalibrationData]:
    """Load a JSON camera calibration file if provided."""
    if calib_path is None or not calib_path.exists():
        return None
    raw = json.loads(calib_path.read_text(encoding="utf-8"))
    K = np.array(raw["camera_matrix"], dtype=np.float64)
    dist = np.array(raw["dist_coeffs"], dtype=np.float64)
    rms = raw.get("rms_error")
    return CalibrationData(camera_matrix=K, dist_coeffs=dist, rms_error=rms)


def save_calibration(calib_path: Path, data: CalibrationData) -> None:
    """Save camera calibration parameters to JSON."""
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "camera_matrix": data.camera_matrix.tolist(),
        "dist_coeffs": data.dist_coeffs.tolist(),
        "rms_error": data.rms_error,
    }
    calib_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def undistort_frame(frame: np.ndarray, calib: Optional[CalibrationData]) -> np.ndarray:
    """Undistort a frame using one-time camera calibration, or return as-is."""
    if calib is None:
        return frame
    return cv2.undistort(frame, calib.camera_matrix, calib.dist_coeffs)
