# Automatic Document & ID Scanner

Turns angled phone photos of documents, notes, or ID cards into flat, rectified scans using Canny edge detection, 4-corner contour approximation (with a Hough-line intersection fallback), perspective homography warping, and adaptive thresholding.

## Key Result
- **Pipeline verification (synthetic desk sample):** Detects quadrilateral corners, rectifies perspective to a uniform aspect ratio, and outputs clean adaptive/CLAHE/color scan variants plus optional multi-page PDF export.

## Repository Structure
- `main.py` — CLI entry point supporting single images, batch folders, and optional PDF export.
- `scanner/geometry.py` — Corner ordering, contour detection, Hough-line fallback, and `warpPerspective` homography.
- `scanner/enhance.py` — Adaptive Gaussian thresholding, CLAHE grayscale/color modes, and corner overlay helper.
- `scanner/pdf_export.py` — Multi-page PDF export via Pillow.
- `tests/test_scanner.py` — Smoke tests for detection, warping, and thresholding.
- `samples/sample_doc.jpg` — Bundled perspective-warped sample document for immediate testing.

## How to Run
```bash
git clone https://github.com/<username>/doc-id-scanner
cd doc-id-scanner
pip install -r requirements.txt
python main.py --input samples/sample_doc.jpg --output output --pdf output/scan.pdf
```

## What I Learned
Combining contour approximation with a Hough-line intersection fallback makes classical document rectification far more resilient to partial occlusion or uneven desk lighting. Watching the perspective warp flatten a skewed page also highlights why consistent corner ordering (`TL, TR, BR, BL`) is essential before computing a homography.

## Built With
Python, OpenCV, NumPy, Pillow
