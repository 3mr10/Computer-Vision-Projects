"""Create a printable A4 checkerboard (9x6 inner corners, 25 mm squares) for calibrating YOUR camera.

  python tools/make_checkerboard.py            # writes tools/checkerboard_9x6_25mm_A4.png

PRINT AT 100% / "Actual size" (not "Fit to page"), on A4 landscape, then stick it on something flat.
Check the print: one square must measure 25 mm with a ruler. If not, pass the measured size to
main.py with --square-size-mm.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("tools/checkerboard_9x6_25mm_A4.png"))
    args = ap.parse_args()

    dpi = 254                      # 25 mm = exactly 250 px at 254 dpi
    sq = 250
    cols, rows = 10, 7             # 10x7 squares -> 9x6 inner corners
    page_w, page_h = 2970, 2100    # A4 landscape (297 x 210 mm) at 254 dpi
    page = np.full((page_h, page_w), 255, np.uint8)
    x0 = (page_w - cols * sq) // 2
    y0 = (page_h - rows * sq) // 2
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                page[y0 + r * sq: y0 + (r + 1) * sq, x0 + c * sq: x0 + (c + 1) * sq] = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(page).save(args.out, dpi=(dpi, dpi))
    print(f"wrote {args.out}  (print at 100% on A4 landscape; squares = 25 mm)")


if __name__ == "__main__":
    main()
