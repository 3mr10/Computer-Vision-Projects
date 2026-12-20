import argparse
from pathlib import Path

from helpers import analyze_coins, draw_detections, load_image, save_outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Count and classify scattered Egyptian coins from an overhead photo."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=Path("sample_inputs/coins.jpg"),
        help="Path to the input overhead coin photograph.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/annotated_coins.jpg"),
        help="Path to save the annotated output image.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path("outputs/summary.json"),
        help="Path to save the JSON detection summary.",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=1600,
        help="Resize input wider than this before processing (0 disables).",
    )
    parser.add_argument(
        "--blur-ksize",
        type=int,
        default=9,
        help="Odd kernel size for GaussianBlur.",
    )
    parser.add_argument("--dp", type=float, default=1.2, help="HoughCircles inverse accumulator ratio.")
    parser.add_argument("--min-dist", type=int, default=45, help="Minimum center distance between coins.")
    parser.add_argument("--param1", type=int, default=120, help="Canny high threshold for HoughCircles.")
    parser.add_argument("--param2", type=int, default=35, help="Accumulator threshold for HoughCircles.")
    parser.add_argument("--min-radius", type=int, default=20, help="Minimum coin radius in pixels.")
    parser.add_argument("--max-radius", type=int, default=140, help="Maximum coin radius in pixels.")
    parser.add_argument(
        "--ref-diameter-mm",
        type=float,
        default=None,
        help="Known reference object diameter in mm (e.g., 25.0 for 1 EGP or 24.26 for a coin/disc).",
    )
    parser.add_argument(
        "--ref-radius-px",
        type=float,
        default=None,
        help="Known reference radius in pixels (if omitted, uses largest detected circle).",
    )
    parser.add_argument(
        "--no-color-check",
        action="store_true",
        help="Disable HSV gold/silver disambiguation check.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image = load_image(args.image, max_width=args.max_width)

    detections, summary = analyze_coins(
        image,
        blur_ksize=args.blur_ksize,
        dp=args.dp,
        min_dist=args.min_dist,
        param1=args.param1,
        param2=args.param2,
        min_radius=args.min_radius,
        max_radius=args.max_radius,
        ref_diameter_mm=args.ref_diameter_mm,
        ref_radius_px=args.ref_radius_px,
        use_color_check=not args.no_color_check,
    )

    annotated = draw_detections(image, detections, total_egp=summary["total_value_egp"])
    save_outputs(
        annotated_image=annotated,
        summary=summary,
        output_image_path=args.output,
        summary_json_path=args.summary_json,
    )

    print(f"Detected coins: {summary['total_coins_detected']}")
    print(f"Calibration:    {summary['calibration_source']}")
    print("Counts:         ", summary["counts_by_denomination"])
    print(f"Total value:    {summary['total_value_egp']:.2f} EGP")
    print(f"Saved image:    {args.output}")
    print(f"Saved summary:  {args.summary_json}")


if __name__ == "__main__":
    main()
