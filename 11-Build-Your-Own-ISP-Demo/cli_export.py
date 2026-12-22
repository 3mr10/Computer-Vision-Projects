import argparse
from pathlib import Path

from helpers import (
    ISPConfig,
    build_comparison_panel,
    list_sample_bayer_files,
    load_bayer_npy,
    load_reference_jpeg,
    run_isp_pipeline,
    save_stage_outputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Headless CLI runner to export all ISP stages and side-by-side comparison."
    )
    parser.add_argument(
        "--bayer",
        type=Path,
        default=None,
        help="Path to a .npy Bayer array (defaults to first bundled sample).",
    )
    parser.add_argument(
        "--ref-jpeg",
        type=Path,
        default=None,
        help="Optional reference phone JPEG for side-by-side comparison.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory to write stage PNGs and comparison image.",
    )
    parser.add_argument("--pattern", type=str, choices=["RGGB", "BGGR", "GBRG", "GRBG"], default="RGGB")
    parser.add_argument("--bit-depth", type=int, default=12)
    parser.add_argument("--black-level", type=float, default=64.0)
    parser.add_argument("--gamma", type=float, default=2.2)
    parser.add_argument("--auto-wb", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.bayer is None:
        samples = list_sample_bayer_files(Path(__file__).resolve().parent / "sample_inputs")
        if not samples:
            raise FileNotFoundError("No .npy Bayer samples found in sample_inputs/.")
        bayer_path = samples[0]
    else:
        bayer_path = args.bayer

    raw_bayer = load_bayer_npy(bayer_path)
    ref_path = args.ref_jpeg
    if ref_path is None:
        candidate = bayer_path.parent / f"{bayer_path.stem}_ref.jpg"
        if candidate.exists():
            ref_path = candidate

    ref_rgb = load_reference_jpeg(ref_path)
    config = ISPConfig(
        pattern=args.pattern,
        bit_depth=args.bit_depth,
        black_level=args.black_level,
        gamma=args.gamma,
        auto_wb=args.auto_wb,
    )
    result = run_isp_pipeline(raw_bayer, config=config)

    comparison = None
    if ref_rgb is not None:
        comparison = build_comparison_panel(result.stages["4_gamma"], ref_rgb)

    save_stage_outputs(args.output_dir, result.stages, comparison_rgb=comparison)
    print(f"Exported ISP stages from {bayer_path} -> {args.output_dir}")


if __name__ == "__main__":
    main()
