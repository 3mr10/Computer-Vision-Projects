# Tier 1 — Landmark & Campus Panorama Stitcher

CLI panorama stitching pipeline built with OpenCV and modular I/O/stitching helpers.

## Setup

```bash
cd Tier1
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Place 2+ overlapping campus/landmark images (named in capture order, e.g., `01.jpg`, `02.jpg`, `03.jpg`) in `sample_inputs/`, then run:

```bash
python main.py --input-dir sample_inputs --output outputs/campus_panorama.jpg
```

## Notes

- For best homography estimation, aim for ~30–50% overlap between consecutive shots and avoid heavy motion blur.
- If you later want a custom SIFT/RANSAC + multi-band blending fallback when `cv2.Stitcher` fails on wide parallax, add it inside `helpers/stitching.py`.
