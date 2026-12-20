from typing import List
import cv2
import numpy as np


STATUS_MESSAGES = {
    cv2.Stitcher_OK: "OK",
    cv2.Stitcher_ERR_NEED_MORE_IMGS: "Need more images or insufficient overlap.",
    cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL: "Homography estimation failed (try more texture/overlap).",
    cv2.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL: "Camera parameter adjustment failed.",
}


def stitch_campus_panorama(
    images: List[np.ndarray],
    mode: str = "panorama",
) -> np.ndarray:
    """Stitch ordered landmark/campus frames using OpenCV's Stitcher pipeline."""
    stitch_mode = (
        cv2.Stitcher_SCANS if mode.lower() == "scans" else cv2.Stitcher_PANORAMA
    )
    stitcher = cv2.Stitcher_create(stitch_mode)

    status, panorama = stitcher.stitch(images)
    if status != cv2.Stitcher_OK or panorama is None:
        detail = STATUS_MESSAGES.get(status, f"Unknown stitcher error code: {status}")
        raise RuntimeError(f"Panorama stitching failed: {detail}")

    return panorama
