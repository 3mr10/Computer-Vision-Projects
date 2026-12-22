"""Copy a downloaded public date-palm leaf dataset into data/leaves/ in this project's layout.

Download one of these (free, browser download):
  * Kaggle "Date Palm Data"            classes: Healthy / Brown Spots / White Scale
  * Mendeley 10.17632/87p453bmkc       (Biskra, Algeria) Healthy / White Cochineal / Brown Leaf Spot
  * Mendeley 10.17632/g684ghfxvg       (Madinah, Saudi Arabia) 8 disorders + healthy, incl. "Leaf Spots"
Extract it, then:

  python prepare_date_palm.py --src "C:\\path\\to\\extracted\\folder" --max-per-class 200

Result: data/leaves/date_palm_healthy/public_001.jpg ... and data/leaves/date_palm_leaf_spot/public_001.jpg ...
Folders are matched by name (case-insensitive): "healthy" -> date_palm_healthy; "brown ... spot" or "leaf spot(s)"
-> date_palm_leaf_spot. Anything else (white scale, deficiencies, ...) is skipped unless you map it yourself:
  --map "White Scale=date_palm_white_scale" --map "Rachis Blight=date_palm_rachis_blight"
"""
import argparse
import re
import shutil
import sys
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def auto_class(folder_name: str):
    n = norm(folder_name)
    if "healthy" in n:
        return "date_palm_healthy"
    if ("brown" in n and "spot" in n) or "leaf spot" in n:
        return "date_palm_leaf_spot"
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="extracted dataset folder (searched recursively)")
    ap.add_argument("--dst", type=Path, default=Path("data/leaves"))
    ap.add_argument("--max-per-class", type=int, default=200)
    ap.add_argument("--map", action="append", default=[], metavar="FOLDER=CLASS",
                    help="extra/override mapping from a source folder name to a class folder name")
    args = ap.parse_args()

    custom = {}
    for m in args.map:
        k, _, v = m.partition("=")
        if not v:
            sys.exit(f"Bad --map '{m}', use FOLDER=CLASS")
        custom[norm(k)] = v.strip()

    # group images by their immediate parent folder
    groups = {}
    for p in sorted(args.src.rglob("*")):
        if p.is_file() and p.suffix.lower() in EXTS:
            groups.setdefault(p.parent.name, []).append(p)
    if not groups:
        sys.exit(f"No images found under {args.src}")

    merged = {}
    for folder, files in groups.items():
        cls = custom.get(norm(folder)) or auto_class(folder)
        if cls is None:
            print(f"skip   {folder}  ({len(files)} images, no mapping)")
            continue
        merged.setdefault(cls, []).extend(files)
        print(f"match  {folder}  ->  {cls}  ({len(files)} images)")

    if not merged:
        sys.exit("Nothing matched. Check folder names or pass --map FOLDER=CLASS.")

    for cls, files in sorted(merged.items()):
        files = sorted(files)
        n = min(args.max_per_class, len(files))
        step = len(files) / n
        pick = [files[int(i * step)] for i in range(n)]  # evenly spread, deterministic
        out = args.dst / cls
        out.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(pick, 1):
            shutil.copy(f, out / f"public_{i:03d}{f.suffix.lower()}")
        print(f"wrote  {out}  ({n} images)")


if __name__ == "__main__":
    main()
