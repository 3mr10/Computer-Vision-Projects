"""Download a SMALL set of real PKLot frames (one lot, one stretch of a day) and build parking_lot.mp4.

Source: Hugging Face mirror of PKLot (CC BY 4.0, Almeida et al. 2015), where every image is its own file,
so no 4.6 GB archive is needed. ~60 frames is roughly 20 MB (4.18 GB / 12,417 images ~ 340 KB each).

Usage:
  python get_small_sample.py --list-dates                       # see dates, weekdays, frame counts
  python get_small_sample.py --date 2012-09-12 --start-hour 11 --end-hour 15 --out-dir sample_inputs
Then define the bays by clicking:
  python pick_bays.py --video sample_inputs/parking_lot.mp4 --out sample_inputs/bays.json
"""
import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

import cv2

REPO = "ShantyCam/pklot"
FOLDER = "data/data_0"


def http_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "pklot-sample/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r), r.headers.get("Link", "")


def list_files(base, date=""):
    """List .jpg names in the folder that start with `date` (all if empty); follows API pagination."""
    url = f"{base}/api/datasets/{REPO}/tree/main/{FOLDER}?limit=1000"
    names = []
    while url:
        items, link = http_json(url)
        names += [Path(i["path"]).name for i in items
                  if i.get("type") == "file" and i["path"].endswith(".jpg") and Path(i["path"]).name.startswith(date)]
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return sorted(names)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default="2012-09-16", help="YYYY-MM-DD (frames are every ~5 min)")
    ap.add_argument("--list-dates", action="store_true", help="print available dates (with weekday and frame count) and exit")
    ap.add_argument("--start-hour", type=int, default=0, help="first hour of day to include (0-23)")
    ap.add_argument("--end-hour", type=int, default=23, help="last hour of day to include (0-23)")
    ap.add_argument("--max-frames", type=int, default=60)
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--out-dir", type=Path, default=Path("sample_inputs"))
    ap.add_argument("--base-url", default="https://huggingface.co")
    args = ap.parse_args()

    if args.list_dates:
        import collections
        import datetime
        per_day = collections.Counter(n[:10] for n in list_files(args.base_url))
        for d, c in sorted(per_day.items()):
            wd = datetime.date.fromisoformat(d).strftime("%a")
            print(f"{d} {wd}  {c} frames")
        return

    def hour_ok(n):
        m = re.match(r"\d{4}-\d{2}-\d{2}_(\d{2})_", n)
        return bool(m) and args.start_hour <= int(m.group(1)) <= args.end_hour

    names = [n for n in list_files(args.base_url, args.date) if hour_ok(n)][: args.max_frames]
    if not names:
        sys.exit(f"No frames found for {args.date} between hours {args.start_hour}-{args.end_hour}. "
                 "Run with --list-dates to see what exists.")
    frames_dir = args.out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for i, n in enumerate(names, 1):
        dst = frames_dir / n
        if not dst.exists():
            urllib.request.urlretrieve(f"{args.base_url}/datasets/{REPO}/resolve/main/{FOLDER}/{n}", dst)
        total += dst.stat().st_size
        print(f"\r{i}/{len(names)} frames  {total/1e6:.1f} MB", end="")
    print()

    first = cv2.imread(str(frames_dir / names[0]))
    h, w = first.shape[:2]
    out = args.out_dir / "parking_lot.mp4"
    wr = None
    for code in ("avc1", "mp4v"):
        wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*code), args.fps, (w, h))
        if wr.isOpened():
            break
    kept = 0
    for n in names:
        img = cv2.imread(str(frames_dir / n))
        if img is not None and img.shape[:2] == (h, w):
            wr.write(img)
            kept += 1
    wr.release()
    print(f"video: {out}  frames: {kept}  size: {w}x{h}  file: {out.stat().st_size/1e6:.1f} MB")
    print("Next: python pick_bays.py --video", out, "--out", args.out_dir / "bays.json")


if __name__ == "__main__":
    main()
