import shutil
from typing import Optional, Tuple
import cv2
import numpy as np


def run_ocr_if_available(bgr: np.ndarray) -> Tuple[Optional[str], str]:
    """Run Tesseract via pytesseract if installed; otherwise return status message."""
    if shutil.which("tesseract") is None:
        return None, "tesseract_binary_not_found"

    try:
        import pytesseract  # type: ignore
    except ImportError:
        return None, "pytesseract_not_installed"

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    try:
        text = pytesseract.image_to_string(rgb, config="--psm 6")
        return text.strip(), "tesseract_ok"
    except Exception as exc:
        return None, f"tesseract_error:{exc}"


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate (Levenshtein edit distance / len(reference))."""
    ref = " ".join(reference.split())
    hyp = " ".join(hypothesis.split())
    if len(ref) == 0:
        return 0.0 if len(hyp) == 0 else 1.0

    dp = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, start=1):
        prev = dp[0]
        dp[0] = i
        for j, hc in enumerate(hyp, start=1):
            temp = dp[j]
            cost = 0 if rc == hc else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[-1] / float(len(ref))


def character_accuracy(reference: str, hypothesis: str) -> float:
    """Return character-level accuracy percentage (clamped to [0, 100])."""
    cer = compute_cer(reference, hypothesis)
    return round(max(0.0, (1.0 - cer) * 100.0), 2)
