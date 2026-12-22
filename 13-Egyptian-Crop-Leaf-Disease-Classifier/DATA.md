# Data sources

## Tomato (included in `data/leaves/`)
Real leaf photos from the **PlantVillage** dataset (colour images, 256x256), copied from
https://github.com/spMohanty/PlantVillage-Dataset (`raw/color/`). 200 evenly spaced images per class:

| folder | PlantVillage class |
|---|---|
| `tomato_healthy` | `Tomato___healthy` |
| `tomato_early_blight` | `Tomato___Early_blight` |
| `tomato_late_blight` | `Tomato___Late_blight` |
| `tomato_leaf_mold` | `Tomato___Leaf_Mold` |

Cite: Hughes & Salathe (2015), "An open access repository of images on plant health to enable the development of
mobile disease diagnostics", arXiv:1511.08060. Check the repository for current licence terms before redistributing.

Note: PlantVillage photos are lab-style (one leaf, plain background) and contain several shots of the same leaf, so a
random train/val split gives optimistic accuracy. Local phone photos (`<class>/local/`) are the realistic test.

## Date palm (not included, download then run the script)
Public sets (free, browser download):
- Kaggle "Date Palm Data" (Healthy / Brown Spots / White Scale)
- Mendeley Data 10.17632/87p453bmkc (Biskra, Algeria: Healthy / White Cochineal / Brown Leaf Spot)
- Mendeley Data 10.17632/g684ghfxvg (Madinah, Saudi Arabia: 8 disorders + healthy, incl. "Leaf Spots")

```bash
python prepare_date_palm.py --src "path/to/extracted/folder" --max-per-class 200
```
This creates `data/leaves/date_palm_healthy/` and `data/leaves/date_palm_leaf_spot/`.

## Your own photos
Put phone photos in `data/leaves/<class>/local/` (any class folder). The loader marks them as source `local`.

Note: `data/` is listed in `.gitignore`, so the images are not committed to GitHub by default.
