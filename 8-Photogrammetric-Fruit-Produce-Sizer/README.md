# Tier 2 — 8. Photogrammetric Fruit & Produce Sizer

Measures real-world produce dimensions (length, width, equivalent diameter, and area in mm/mm²) from a single calibrated overhead photograph using a known reference object on the same plane, Otsu/GrabCut segmentation, and an HSV ripeness/color-grade check.

## Pipeline

1. **One-time camera calibration** (`helpers/calibration.py`) undistorts lens curvature from checkerboard intrinsics or a saved `calibration.json`.
2. **Reference-plane scaling** (`compute_plane_scale_mm_per_px`) converts pixel measurements into millimeters using an in-frame ruler or reference card.
3. **Segmentation** (`segment_produce`) uses Otsu thresholding (and optionally Otsu-seeded GrabCut) to isolate produce items.
4. **Metric back-projection & ripeness grading** (`measure_produce_image`, `classify_ripeness_hsv`) computes real-world dimensions and assigns an HSV ripeness/color label.
5. **Export** writes `outputs/measurements.csv`, `outputs/measurements.json`, `outputs/overlays/`, and `outputs/masks/`.

## Data

There are no produce photos included: this project needs photos from your own camera. See `CAPTURE_GUIDE.md` (printable checkerboard, capture steps, reference-length tool). `sample_inputs/calib_board/` holds 13 real OpenCV checkerboard photos that demonstrate the calibration step only. `sample_inputs/synthetic_demo/` holds the old synthetic images, kept for reference.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

```bash
python main.py --input-dir sample_inputs/produce --ref-length-mm 100.0 --ref-length-px 400.0 --output-dir outputs
```

To run one-time checkerboard calibration first:

```bash
python main.py --calib-images-dir sample_inputs/calib_board --square-size-mm 25.0 --input-dir sample_inputs/produce --ref-length-mm 100.0 --ref-length-px 400.0
```
