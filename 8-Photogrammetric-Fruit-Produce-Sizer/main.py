import argparse
from pathlib import Path
from typing import List

from helpers import (
    calibrate_from_checkerboard,
    compute_plane_scale_mm_per_px,
    draw_measurement_overlay,
    list_images,
    load_calibration,
    load_image,
    measure_produce_image,
    save_calibration,
    save_measurement_outputs,
    undistort_image,
)
from helpers.io_utils import measurements_to_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Photogrammetric Fruit & Produce Sizer with camera calibration, segmentation, and ripeness grading."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("sample_inputs/produce"),
        help="Directory of produce images placed next to a reference object.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory to write CSV/JSON measurements, masks, and overlays.",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("sample_inputs/calibration.json"),
        help="Optional one-time camera calibration JSON.",
    )
    parser.add_argument(
        "--calib-images-dir",
        type=Path,
        default=None,
        help="Optional folder of checkerboard photos to run one-time calibration first.",
    )
    parser.add_argument(
        "--board-cols",
        type=int,
        default=9,
        help="Inner checkerboard columns (default: 9).",
    )
    parser.add_argument(
        "--board-rows",
        type=int,
        default=6,
        help="Inner checkerboard rows (default: 6).",
    )
    parser.add_argument(
        "--square-size-mm",
        type=float,
        default=25.0,
        help="Checkerboard square size in mm (default: 25.0).",
    )
    parser.add_argument(
        "--ref-length-mm",
        type=float,
        default=None,
        help="Known length of in-frame reference object (e.g., 100.0 mm ruler segment or 85.6 mm card).",
    )
    parser.add_argument(
        "--ref-length-px",
        type=float,
        default=None,
        help="Measured pixel length of the reference object on the same plane.",
    )
    parser.add_argument(
        "--segment-method",
        type=str,
        choices=["grabcut", "otsu"],
        default="grabcut",
        help="Segmentation algorithm (default: grabcut seeded by Otsu).",
    )
    parser.add_argument(
        "--min-area-px",
        type=int,
        default=1200,
        help="Minimum contour area in pixels to keep as produce.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    calib = load_calibration(args.calibration)
    if args.calib_images_dir is not None:
        calib_paths = list_images(args.calib_images_dir)
        calib = calibrate_from_checkerboard(
            calib_paths,
            pattern_size=(args.board_cols, args.board_rows),
            square_size_mm=args.square_size_mm,
        )
        save_calibration(args.calibration, calib)
        print(f"Saved calibration (RMS={calib.rms_error:.3f} px) -> {args.calibration}")

    mm_per_px, scale_source = compute_plane_scale_mm_per_px(
        ref_length_mm=args.ref_length_mm,
        ref_length_px=args.ref_length_px,
    )

    image_paths = list_images(args.input_dir)
    all_records: List[dict] = []
    overlays = {}
    masks = {}

    for idx, p in enumerate(image_paths, start=1):
        img = load_image(p)
        undist = undistort_image(img, calib)
        items, mask, _ = measure_produce_image(
            undist,
            mm_per_px=mm_per_px,
            method=args.segment_method,
            min_area_px=args.min_area_px,
        )
        all_records.extend(measurements_to_rows(p.name, items))
        stem = f"{idx:02d}_{p.stem}"
        overlays[stem] = draw_measurement_overlay(undist, items, scale_source=scale_source)
        masks[stem] = mask

    save_measurement_outputs(
        output_dir=args.output_dir,
        records=all_records,
        overlays=overlays,
        masks=masks,
    )

    print(f"Processed images: {len(image_paths)}")
    print(f"Items measured:   {len(all_records)}")
    print(f"Scale source:     {scale_source}")
    print(f"Outputs written:  {args.output_dir}")


if __name__ == "__main__":
    main()
