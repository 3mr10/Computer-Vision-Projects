import argparse
from pathlib import Path
from typing import Any, Dict, List

from helpers import (
    apply_isp_correction,
    character_accuracy,
    compute_cer,
    list_images,
    load_ground_truth_text,
    load_image,
    rectify_document,
    run_ocr_if_available,
    save_rectification_outputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pilgrim ID & Luggage-Tag Rectifier with homography, ISP white balance + CLAHE, and optional OCR."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("sample_inputs/tags"),
        help="Directory of photographed ID cards or luggage tags.",
    )
    parser.add_argument(
        "--gt-dir",
        type=Path,
        default=Path("sample_inputs/ground_truth"),
        help="Optional directory of <stem>.txt ground-truth transcripts for character accuracy.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for rectified/enhanced images, OCR transcripts, CSV, and JSON.",
    )
    parser.add_argument("--out-width", type=int, default=1000, help="Rectified output width in px.")
    parser.add_argument("--out-height", type=int, default=630, help="Rectified output height in px.")
    parser.add_argument("--clahe-clip", type=float, default=2.5, help="CLAHE clip limit on LAB L-channel.")
    parser.add_argument(
        "--sharpen",
        type=float,
        default=0.35,
        help="Subtle unsharp-mask strength after CLAHE (0 disables).",
    )
    parser.add_argument(
        "--run-ocr",
        action="store_true",
        help="Attempt Tesseract OCR (stretch goal) if tesseract & pytesseract are installed.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_paths = list_images(args.input_dir)

    rect_imgs = {}
    enh_imgs = {}
    ocr_texts = {}
    records: List[Dict[str, Any]] = []

    for idx, p in enumerate(image_paths, start=1):
        img = load_image(p)
        rect, method = rectify_document(
            img, out_width=args.out_width, out_height=args.out_height
        )
        isp = apply_isp_correction(
            rect,
            clip_limit=args.clahe_clip,
            sharpen_strength=args.sharpen,
        )

        stem = f"{idx:02d}_{p.stem}"
        rect_imgs[stem] = rect
        enh_imgs[stem] = isp

        rec: Dict[str, Any] = {
            "source_file": p.name,
            "rectification_method": method,
            "ocr_status": "skipped",
            "char_accuracy_pct": None,
            "cer": None,
        }

        if args.run_ocr:
            hyp, status = run_ocr_if_available(isp)
            rec["ocr_status"] = status
            if hyp is not None:
                ocr_texts[stem] = hyp
                gt = load_ground_truth_text(args.gt_dir, p.stem)
                if gt is not None:
                    rec["cer"] = round(compute_cer(gt, hyp), 4)
                    rec["char_accuracy_pct"] = character_accuracy(gt, hyp)

        records.append(rec)

    save_rectification_outputs(
        output_dir=args.output_dir,
        records=records,
        rectified_images=rect_imgs,
        enhanced_images=enh_imgs,
        ocr_texts=ocr_texts,
    )

    print(f"Processed images: {len(image_paths)}")
    print(f"Outputs written:  {args.output_dir}")
    if args.run_ocr:
        accs = [r["char_accuracy_pct"] for r in records if r["char_accuracy_pct"] is not None]
        if accs:
            print(f"Mean char acc:    {sum(accs)/len(accs):.2f}%")
        else:
            print(f"OCR status:       {records[0]['ocr_status'] if records else 'n/a'}")


if __name__ == "__main__":
    main()
