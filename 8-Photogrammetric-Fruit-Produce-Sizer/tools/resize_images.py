"""Resize a folder of photos to the same width so calibration and produce photos match what main.py expects.

main.py downsizes produce photos to at most 1800 px wide, but calibration reads photos at full size. Run
BOTH your checkerboard photos and your produce photos through this tool with the same --width so the
camera intrinsics and the measured pixels refer to the same image scale:

  python tools/resize_images.py --in raw/calib  --out sample_inputs/calib_board --width 1600
  python tools/resize_images.py --in raw/produce --out sample_inputs/produce    --width 1600
"""
import argparse
from pathlib import Path

import cv2

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", type=Path, required=True)
    ap.add_argument("--out", dest="dst", type=Path, required=True)
    ap.add_argument("--width", type=int, default=1600)
    args = ap.parse_args()
    args.dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(args.src.iterdir()):
        if p.suffix.lower() not in EXTS:
            continue
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        if img.shape[1] > args.width:
            s = args.width / img.shape[1]
            img = cv2.resize(img, (args.width, int(round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(args.dst / (p.stem + ".jpg")), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        n += 1
    print(f"wrote {n} images to {args.dst}")


if __name__ == "__main__":
    main()
