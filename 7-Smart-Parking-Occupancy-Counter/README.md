# Tier 2 — 7. Smart Parking Occupancy Counter

Monitors marked parking bays from a fixed overhead/angled camera using one-time camera calibration, per-bay polygon ROIs, per-bay texture analysis (brightness-normalised contrast and gradient density), temporal smoothing, CSV logging, and an occupancy-rate chart.

## Pipeline

1. **One-time camera calibration** (`helpers/calibration.py`) undistorts lens curvature before ROI evaluation.
2. **Bay ROI definition** (`sample_inputs/bays.json`) maps each parking bay to an image polygon.
3. **Per-bay texture analysis** (`helpers/occupancy.py`) measures, inside each bay (shrunk 25% to skip the painted border lines), `contrast_cv = std/mean` brightness and `grad_density = mean Sobel gradient / mean brightness`. A bay is occupied when both pass their thresholds. Dividing by the bay's own brightness makes this independent of camera auto-exposure; MOG2 was removed because a global brightness change (or a time-lapse) turned every bay into foreground.
4. **Temporal smoothing** uses a sliding majority-vote buffer to suppress passing pedestrians, lighting flickers, and brief shadows.
5. **Logging & visualization** writes `outputs/occupancy_log.csv`, `outputs/occupancy_rate.png`, and optionally `outputs/annotated_parking.mp4`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

```bash
python main.py --video sample_inputs/parking_lot.mp4 --bays sample_inputs/bays.json --sample-every-sec 0.2 --output-dir outputs --save-video
```

Use `--sample-every-sec` = 1/fps of the clip to process every frame (0.2 for a 5 fps time-lapse). Thresholds: `--cv-threshold` (default 0.15), `--grad-threshold` (default 0.30); re-tune for a new lot (check `contrast_cv`/`grad_density` in `outputs/occupancy_log.csv` for known-empty vs known-occupied bays).
