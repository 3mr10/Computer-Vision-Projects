import argparse
from pathlib import Path

from helpers import load_images, save_panorama, stitch_campus_panorama


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stitch overlapping landmark or campus photos into a panorama."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("sample_inputs"),
        help="Directory containing ordered overlapping images.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/panorama.jpg"),
        help="Destination path for the stitched panorama.",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=1600,
        help="Resize images wider than this before stitching (0 to disable).",
    )
    parser.add_argument(
        "--mode",
        choices=["panorama", "scans"],
        default="panorama",
        help="OpenCV stitching mode.",
    )
    parser.add_argument(
        "--no-crop",
        action="store_true",
        help="Keep full canvas including black warped borders.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    images = load_images(args.input_dir, max_width=args.max_width)
    panorama = stitch_campus_panorama(images, mode=args.mode)
    saved_path = save_panorama(
        panorama,
        args.output,
        crop_black_borders=not args.no_crop,
    )
    print(f"Saved panorama to: {saved_path} (shape={panorama.shape})")


if __name__ == "__main__":
    main()
