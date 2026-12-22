# Tier 3 — 13. Egyptian Crop Leaf-Disease Classifier (Capstone)

Classifies crop leaf diseases (e.g., tomato, date palm) by comparing a **Week 11 classical baseline** (HSV color histograms + Sobel/Laplacian texture descriptors + kNN) against a **Week 12 transfer-learned CNN** (frozen pretrained backbone + new classification head), with an optional Gradio app for Hugging Face Spaces.

## Expected Dataset Layout

Place public dataset images (e.g., PlantVillage-style) and optional self-captured local leaf photos under `data/leaves/`:

```text
data/leaves/
  tomato_healthy/
    public_001.jpg
    local/
      campus_01.jpg
  tomato_early_blight/
    public_001.jpg
```

Real data is already in `data/leaves/` (tomato, from PlantVillage). See `DATA.md` for sources and how to add date palm and your own photos.

## Setup

Classical baseline (lightweight):

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Transfer-learned CNN + Gradio demo:

```bash
pip install -r requirements-cnn.txt
```

## Workflow

1. **Classical baseline (Week 11):**
   ```bash
   python train_knn.py --data-dir data/leaves --k 3 --output-json outputs/knn_metrics.json
   ```
2. **Transfer-learned CNN (Week 12):**
   ```bash
   python train_cnn.py --data-dir data/leaves --backbone mobilenet_v2 --epochs 5
   ```
3. **Compare & report accuracy delta:**
   ```bash
   python compare_models.py
   ```
4. **Hugging Face Spaces demo (stretch goal):**
   ```bash
   python hf_app.py
   ```
