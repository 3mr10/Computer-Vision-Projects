import argparse
from pathlib import Path

import cv2

from helpers import (
    ParkingOccupancyTracker,
    append_occupancy_log,
    draw_parking_overlay,
    load_bays_config,
    load_calibration,
    save_occupancy_chart,
    undistort_frame,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smart Parking Occupancy Counter using calibration, per-bay texture/edge analysis, and temporal smoothing."
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=Path("sample_inputs/parking_lot.mp4"),
        help="Path to fixed-camera parking-lot video clip.",
    )
    parser.add_argument(
        "--bays",
        type=Path,
        default=Path("sample_inputs/bays.json"),
        help="Path to JSON polygon ROI definitions for each parking bay.",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("sample_inputs/calibration.json"),
        help="Optional one-time camera calibration JSON.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for annotated video, CSV occupancy log, and chart.",
    )
    parser.add_argument(
        "--sample-every-sec",
        type=float,
        default=1.0,
        help="Sampling interval in seconds for logging/processing.",
    )
    parser.add_argument(
        "--history-len",
        type=int,
        default=8,
        help="Temporal smoothing window (number of sampled frames).",
    )
    parser.add_argument(
        "--cv-threshold",
        type=float,
        default=0.15,
        help="Min brightness coefficient of variation (std/mean) inside a bay to count as occupied.",
    )
    parser.add_argument(
        "--grad-threshold",
        type=float,
        default=0.30,
        help="Min normalised gradient density inside a bay to count as occupied.",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Save an annotated output video (outputs/annotated_parking.mp4).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.video.exists():
        raise FileNotFoundError(f"Video not found: {args.video}")

    bays_config = load_bays_config(args.bays)
    calib = load_calibration(args.calibration)

    tracker = ParkingOccupancyTracker(
        bays_config=bays_config,
        history_len=args.history_len,
        cv_threshold=args.cv_threshold,
        grad_threshold=args.grad_threshold,
    )

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step_frames = max(1, int(round(fps * args.sample_every_sec)))

    writer = None
    if args.save_video:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out_video = args.output_dir / "annotated_parking.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_fps = max(1.0, fps / step_frames)
        writer = cv2.VideoWriter(str(out_video), fourcc, out_fps, (frame_w, frame_h))

    log_csv = args.output_dir / "occupancy_log.csv"
    if log_csv.exists():
        log_csv.unlink()

    frame_idx = 0
    sampled_idx = 0
    latest_states = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % step_frames == 0:
            rect = undistort_frame(frame, calib)
            states = tracker.update(rect)
            latest_states = states
            ts_sec = frame_idx / fps

            rows = [
                {
                    "timestamp_sec": round(ts_sec, 2),
                    "frame_idx": sampled_idx,
                    "bay_id": st.bay_id,
                    "occupied": int(st.occupied),
                    "contrast_cv": st.contrast_cv,
                    "grad_density": st.grad_density,
                    "confidence": st.confidence,
                }
                for st in states
            ]
            append_occupancy_log(log_csv, rows)

            annotated = draw_parking_overlay(rect, states, timestamp_sec=ts_sec)
            if writer is not None:
                writer.write(annotated)
            sampled_idx += 1

        frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()

    chart_path = args.output_dir / "occupancy_rate.png"
    save_occupancy_chart(log_csv, chart_path)

    occ_now = sum(1 for s in latest_states if s.occupied)
    print(f"Sampled frames: {sampled_idx}")
    print(f"Latest bays:    {occ_now}/{len(latest_states)} occupied")
    print(f"Log CSV:        {log_csv}")
    print(f"Chart PNG:      {chart_path}")


if __name__ == "__main__":
    main()
