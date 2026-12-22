# Tier 2 — 9. Pilgrim ID & Luggage-Tag Rectifier

Rectifies and enhances photographed ID cards or luggage tags captured under harsh outdoor sun/shadow lighting using 4-corner homography rectification, Gray-World white balance, LAB CLAHE local contrast enhancement, and optional Tesseract OCR character-accuracy evaluation.

## Pipeline

1. **Quadrilateral detection & homography rectification** (`helpers/rectify.py`) aligns angled/tilted tags to a canonical plane.
2. **ISP correction stage** (`helpers/isp.py`) applies Gray-World white balance, bilateral denoising, LAB `CLAHE` local contrast enhancement, and subtle unsharp masking.
3. **Optional OCR & CER evaluation** (`helpers/ocr_eval.py`) runs Tesseract if available and compares against `sample_inputs/ground_truth/<stem>.txt`.
4. **Export** saves `outputs/rectified/`, `outputs/enhanced/`, `outputs/ocr/`, `outputs/summary.csv`, and `outputs/summary.json`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

```bash
python main.py --input-dir sample_inputs/tags --output-dir outputs
```

With Tesseract stretch goal (requires system `tesseract` + `pytesseract`):

```bash
python main.py --input-dir sample_inputs/tags --gt-dir sample_inputs/ground_truth --output-dir outputs --run-ocr
```
