from dataclasses import dataclass
import json
from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class CalibrationData:
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    rms_error: Optional[float] = None


def calibrate_from_checkerboard(
    image_paths: List[Path],
    pattern_size: Tuple[int, int] = (9, 6),
    square_size_mm: float = 25.0,
) -> CalibrationData:
    """Compute camera intrinsics and distortion from checkerboard calibration photos."""
    cols, rows = pattern_size
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_mm)

    objpoints: List[np.ndarray] = []
    imgpoints: List[np.ndarray] = []
    img_size: Optional[Tuple[int, int]] = None

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for p in image_paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_size = (gray.shape[1], gray.shape[0])
        found, corners = cv2.findChessboardCorners(gray, pattern_size, None)
        if found:
            refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            objpoints.append(objp)
            imgpoints.append(refined)

    if len(objpoints) < 3 or img_size is None:
        raise RuntimeError(
            f"Need at least 3 valid checkerboard views; found {len(objpoints)}."
        )

    rms, K, dist, _, _ = cv2.calibrateCamera(
        objpoints, imgpoints, img_size, None, None
    )
    return CalibrationData(camera_matrix=K, dist_coeffs=dist, rms_error=float(rms))


def load_calibration(calib_path: Optional[Path]) -> Optional[CalibrationData]:
    """Load camera calibration parameters from JSON."""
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


def undistort_image(img: np.ndarray, calib: Optional[CalibrationData]) -> np.ndarray:
    """Undistort an image using calibrated intrinsics if available."""
    if calib is None:
        return img
    return cv2.undistort(img, calib.camera_matrix, calib.dist_coeffs)
