"""Click the bays on the first video frame and save bays.json for main.py.

For each bay click its 4 corners (any consistent order), then the bay is saved automatically.
Keys: u = undo last point/bay, s or Enter = save & quit, q/Esc = quit without saving.

Usage: python pick_bays.py --video sample_inputs/parking_lot.mp4 --out sample_inputs/bays.json
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def build_bays(points, per_bay=4):
    """Group a flat list of clicked (x, y) points into bay dicts; extra points are ignored."""
    bays = []
    for i in range(len(points) // per_bay):
        poly = points[i * per_bay:(i + 1) * per_bay]
        bays.append({"id": f"BAY-{i + 1}", "polygon": [[int(x), int(y)] for x, y in poly]})
    return bays


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("sample_inputs/bays.json"))
    ap.add_argument("--points-per-bay", type=int, default=4)
    args = ap.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit(f"Cannot read a frame from {args.video}")

    pts = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y))

    cv2.namedWindow("pick bays", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("pick bays", on_mouse)
    k = args.points_per_bay
    while True:
        view = frame.copy()
        bays = build_bays(pts, k)
        for b in bays:
            cv2.polylines(view, [np.array(b["polygon"], np.int32)], True, (0, 220, 0), 2)
            cx, cy = np.mean(b["polygon"], axis=0).astype(int)
            cv2.putText(view, b["id"], (cx - 25, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        for p in pts[len(bays) * k:]:
            cv2.circle(view, p, 4, (0, 0, 255), -1)
        cv2.putText(view, f"bays: {len(bays)}  | click {k} corners per bay | u undo, s save, q quit",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("pick bays", view)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("u") and pts:
            pts.pop()
        elif key in (ord("s"), 13):
            break
        elif key in (ord("q"), 27):
            sys.exit("Quit without saving.")
    cv2.destroyAllWindows()

    bays = build_bays(pts, k)
    if not bays:
        sys.exit("No complete bays selected; nothing saved.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"bays": bays}, indent=2), encoding="utf-8")
    print(f"saved {len(bays)} bays -> {args.out}")


if __name__ == "__main__":
    main()
