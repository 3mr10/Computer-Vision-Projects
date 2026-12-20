# Tier 1 — Egyptian Currency Coin Counter & Sorter

Counts and classifies scattered Egyptian coins from a single overhead photo using classical OpenCV circle detection, reference-based radius calibration, and an optional HSV gold/silver disambiguation check.

## Pipeline

1. **Gaussian blur** (`cv2.GaussianBlur`) to suppress paper/table grain before edge detection.
2. **Circle detection** (`cv2.HoughCircles`) to localize coins and estimate pixel radii.
3. **Calibration & binning** to convert pixel radii into approximate millimeters using a known reference object in-frame, then bin against circulating Egyptian coin sizes (`0.25`, `0.50`, `1.00 EGP`).
4. **Color/texture stretch check** (HSV brass/gold ratio inside each coin) to help separate similarly sized denominations.
5. **Summary & annotation** to output an overlay image and `outputs/summary.json` with total value in EGP.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

Place an overhead photo on a plain background in `sample_inputs/coins.jpg`, then run:

```bash
python main.py --image sample_inputs/coins.jpg --ref-diameter-mm 25.0 --output outputs/annotated_coins.jpg
```

## Notes & Limitations

- Lighting glare, overlapping coins, and perspective tilt affect `HoughCircles` accuracy; shoot straight down with diffuse lighting.
- Diameter thresholds in `helpers/detector.py` are approximate reference values—tune them or pass `--ref-radius-px` for higher precision.
