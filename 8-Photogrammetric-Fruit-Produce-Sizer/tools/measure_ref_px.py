"""Click the two ends of the reference object to get its length in pixels (for --ref-length-px).

The image is loaded and undistorted exactly like main.py does (same downscale, same calibration),
so the pixel length you click is the one the sizer will use.

  python tools/measure_ref_px.py --image sample_inputs/produce/photo1.jpg --ref-length-mm 85.6
  (85.6 mm = long edge of a standard credit/ID card; use 100 for a 10 cm ruler segment)

Click the two ends of the reference's long edge. Keys: u = undo, s/Enter = accept, q/Esc = quit.
"""
import argparse
import math
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from helpers import load_calibration, load_image, undistort_image  # noqa: E402


def px_distance(p1, p2) -> float:
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, default=Path("sample_inputs/calibration.json"))
    ap.add_argument("--ref-length-mm", type=float, default=85.6)
    args = ap.parse_args()

    img = undistort_image(load_image(args.image), load_calibration(args.calibration))
    pts = []

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((x, y))

    cv2.namedWindow("measure reference", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("measure reference", on_mouse)
    while True:
        view = img.copy()
        for p in pts:
            cv2.circle(view, p, 5, (0, 0, 255), -1)
        msg = "click 2 ends of the reference" if len(pts) < 2 else f"{px_distance(*pts):.1f} px  (s = accept, u = undo)"
        if len(pts) == 2:
            cv2.line(view, pts[0], pts[1], (0, 255, 255), 2)
        cv2.putText(view, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("measure reference", view)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("u") and pts:
            pts.pop()
        elif k in (ord("s"), 13) and len(pts) == 2:
            break
        elif k in (ord("q"), 27):
            sys.exit("Quit without measuring.")
    cv2.destroyAllWindows()

    px = px_distance(*pts)
    print(f"reference length: {px:.1f} px = {args.ref_length_mm} mm  ->  {args.ref_length_mm / px:.4f} mm/px")
    print("\nRun the sizer with:")
    print(f"  python main.py --input-dir sample_inputs/produce --ref-length-mm {args.ref_length_mm} "
          f"--ref-length-px {px:.1f} --output-dir outputs")
    print("(valid only for photos taken with the same camera, same distance, and the reference on the same plane as the produce)")


if __name__ == "__main__":
    main()
