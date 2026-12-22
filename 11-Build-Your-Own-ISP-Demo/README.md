# Tier 2 — 11. Build-Your-Own-ISP Demo

An interactive Streamlit web app (plus headless CLI exporter) that packages Lab 9's mini-ISP pipeline (**black-level subtraction -> demosaicing -> white balance -> gamma encoding**) so visitors can step through every stage live on RAW-like Bayer images and compare against a reference phone JPEG.

## Pipeline

1. **Raw Bayer input** (`.npy` sensor array or simulated Bayer from an uploaded RGB photo).
2. **Black-level subtraction** removes the optical pedestal and normalizes to linear `[0, 1]`.
3. **Demosaicing** reconstructs full RGB via OpenCV Bayer interpolation (`RGGB`, `BGGR`, `GBRG`, `GRBG`).
4. **White balance** applies manual `(R, G, B)` gains or Gray-World auto balance.
5. **Gamma encoding** applies power-law OETF correction for display, with optional side-by-side comparison against a reference JPEG.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

Interactive Streamlit app:

```bash
streamlit run app.py
```

Headless stage export (for demos/screenshots):

```bash
python cli_export.py --output-dir outputs
```
