import csv
import json
from pathlib import Path
from typing import Any, Dict, List
import cv2
import numpy as np


def load_bays_config(bays_path: Path) -> List[Dict[str, Any]]:
    """Load marked parking bay polygons from JSON."""
    if not bays_path.exists():
        raise FileNotFoundError(f"Parking bays config not found: {bays_path}")
    raw = json.loads(bays_path.read_text(encoding="utf-8"))
    bays = raw.get("bays", raw)
    if not isinstance(bays, list) or not bays:
        raise ValueError("Parking bays config must contain a non-empty 'bays' list.")
    return bays


def append_occupancy_log(csv_path: Path, rows: List[Dict[str, Any]]) -> None:
    """Append per-timestamp bay occupancy records to a CSV log."""
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp_sec",
        "frame_idx",
        "bay_id",
        "occupied",
        "contrast_cv",
        "grad_density",
        "confidence",
    ]
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def save_occupancy_chart(csv_path: Path, output_png: Path) -> None:
    """Render a simple occupancy-rate chart over time using OpenCV (no extra deps)."""
    if not csv_path.exists():
        return

    by_frame: Dict[int, List[int]] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            f_idx = int(row["frame_idx"])
            occ = 1 if str(row["occupied"]).lower() in {"1", "true", "yes"} else 0
            by_frame.setdefault(f_idx, []).append(occ)

    if not by_frame:
        return

    frames = sorted(by_frame.keys())
    rates = [100.0 * sum(by_frame[k]) / len(by_frame[k]) for k in frames]

    width, height = 960, 480
    pad_l, pad_r, pad_t, pad_b = 70, 30, 60, 60
    canvas = np.full((height, width, 3), 248, dtype=np.uint8)

    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    # Axes & grid
    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + plot_w, pad_t + plot_h), (60, 60, 60), 2)
    for pct in (0, 25, 50, 75, 100):
        y = pad_t + plot_h - int(round((pct / 100.0) * plot_h))
        cv2.line(canvas, (pad_l, y), (pad_l + plot_w, y), (215, 215, 215), 1)
        cv2.putText(canvas, f"{pct}%", (15, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 50, 50), 1)

    pts = []
    n = max(1, len(frames) - 1)
    for i, rate in enumerate(rates):
        x = pad_l + int(round((i / n) * plot_w))
        y = pad_t + plot_h - int(round((rate / 100.0) * plot_h))
        pts.append((x, y))

    if len(pts) >= 2:
        cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, (30, 130, 220), 3, cv2.LINE_AA)
    for x, y in pts:
        cv2.circle(canvas, (x, y), 3, (20, 80, 160), -1)

    cv2.putText(
        canvas,
        "Parking Occupancy Rate Over Time",
        (pad_l, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Samples: {len(frames)} | Latest: {rates[-1]:.1f}% | Mean: {np.mean(rates):.1f}%",
        (pad_l, height - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (60, 60, 60),
        1,
        cv2.LINE_AA,
    )

    output_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_png), canvas)
