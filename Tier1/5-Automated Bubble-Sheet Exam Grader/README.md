# Tier 1 — Automated Bubble-Sheet Exam Grader

Grades multiple-choice bubble sheets from photographed scans using 4-corner homography rectification, adaptive thresholding, contour sanity checks, filled-bubble ratio scoring, per-question item analysis (facility index), and a manual review queue for ambiguous or multiple marks.

## Pipeline

1. **Corner marker detection & homography rectification** (if the sheet has no corner markers it is only scaled, never stretched) (`detect_corner_markers`, `rectify_sheet`) aligns tilted or photographed sheets to a canonical `1200x1600` coordinate frame.
2. **Illumination-normalised thresholding** (`binarize_dark`: background division + Otsu) so solid filled bubbles stay solid.
3. **Bubble detection & grid building** (`detect_bubbles`, `layout_from_detections`) finds the bubbles in the image and groups them into columns/rows/options; falls back to the fixed template if the count does not match the config.
4. **Filled-bubble ratio & classification** scores each option (`A`–`D`) by dark-pixel fill ratio, compares against `answer_key.json`, and flags ambiguous/multiple marks for manual review.
5. **Reporting** exports `student_scores.csv`, `item_analysis.csv` (facility index per question), `manual_review_queue.json`, and annotated sheet overlays.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

Place photographed/scanned sheets inside `sample_inputs/sheets/` and verify `sample_inputs/answer_key.json`, then run:

```bash
python main.py --input-dir sample_inputs/sheets --answer-key sample_inputs/answer_key.json --output-dir outputs
```

## Template Calibration

If you print a custom bubble-sheet layout, pass a JSON override via `--config template_config.json` matching the keys in `DEFAULT_CONFIG` (`helpers/grader.py`).

## Config notes

`options` (default A-E), `columns` (question ranges) and `fill_threshold` (default 0.75) must match your sheet. The answer key may only use letters listed in `options`; otherwise the sheet is flagged.
