"""CLI entry point for Automatic Document & ID Scanner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import cv2

from scanner.enhance import draw_corner_overlay, enhance_scan
from scanner.geometry import detect_document_corners, warp_document
from scanner.pdf_export import images_to_pdf

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def process_image(
    input_path: Path,
    output_dir: Path,
    method: str = "auto",
    mode: str = "adaptive",
    block_size: int = 25,
    c_value: int = 10,
    output_width: int | None = None,
    save_overlay: bool = True,
) -> dict:
    image = cv2.imread(str(input_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {input_path}")

    corners, used_method = detect_document_corners(image, method=method)
    warped = warp_document(image, corners, output_width=output_width)
    scanned = enhance_scan(warped, mode=mode, block_size=block_size, c_value=c_value)

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem
    scan_path = output_dir / f"{stem}_scanned.png"
    warped_path = output_dir / f"{stem}_warped.png"
    cv2.imwrite(str(scan_path), scanned)
    cv2.imwrite(str(warped_path), warped)

    overlay_path = None
    if save_overlay:
        overlay = draw_corner_overlay(image, corners)
        overlay_path = output_dir / f"{stem}_overlay.png"
        cv2.imwrite(str(overlay_path), overlay)

    return {
        "input": str(input_path),
        "detection_method": used_method,
        "corners": corners.tolist(),
        "warped_shape": list(warped.shape[:2]),
        "scanned_shape": list(scanned.shape[:2]),
        "scanned_file": str(scan_path),
        "overlay_file": str(overlay_path) if overlay_path else None,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Automatic Document & ID Scanner")
    parser.add_argument("--input", required=True, type=Path, help="Input image or folder of images")
    parser.add_argument("--output", default=Path("output"), type=Path, help="Output directory")
    parser.add_argument("--method", default="auto", choices=["auto", "contour", "hough"])
    parser.add_argument("--mode", default="adaptive", choices=["adaptive", "gray", "color"])
    parser.add_argument("--block-size", default=25, type=int)
    parser.add_argument("--c-value", default=10, type=int)
    parser.add_argument("--width", default=None, type=int, help="Optional rectified output width")
    parser.add_argument("--pdf", default=None, type=Path, help="Optional output PDF path")
    parser.add_argument("--no-overlay", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.input.is_dir():
        files = sorted(p for p in args.input.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    else:
        files = [args.input]

    if not files:
        raise SystemExit(f"No supported images found in: {args.input}")

    results = []
    scanned_files = []
    for path in files:
        info = process_image(
            input_path=path,
            output_dir=args.output,
            method=args.method,
            mode=args.mode,
            block_size=args.block_size,
            c_value=args.c_value,
            output_width=args.width,
            save_overlay=not args.no_overlay,
        )
        results.append(info)
        scanned_files.append(Path(info["scanned_file"]))

    if args.pdf:
        pdf_out = images_to_pdf(scanned_files, args.pdf)
        print(f"Exported PDF: {pdf_out}")

    print(json.dumps({"processed": len(results), "results": results}, indent=2))


if __name__ == "__main__":
    main()
