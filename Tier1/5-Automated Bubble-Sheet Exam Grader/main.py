import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from helpers import (
    DEFAULT_CONFIG,
    compute_item_analysis,
    grade_sheet,
    list_sheet_images,
    load_answer_key,
    load_image,
    save_grading_outputs,
)
from helpers.grader import results_to_review_queue


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated Bubble-Sheet Exam Grader with homography rectification & item analysis."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("sample_inputs/sheets"),
        help="Directory containing photographed/scanned bubble sheets.",
    )
    parser.add_argument(
        "--answer-key",
        type=Path,
        default=Path("sample_inputs/answer_key.json"),
        help="Path to JSON answer key (e.g., {'1': 'A', '2': 'C', ...}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory to write CSV reports, review queue JSON, and overlays.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional JSON file overriding DEFAULT_CONFIG template coordinates/thresholds.",
    )
    parser.add_argument(
        "--fill-threshold",
        type=float,
        default=None,
        help="Override bubble fill ratio threshold (default: 0.75).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config: Dict[str, Any] = dict(DEFAULT_CONFIG)
    if args.config is not None:
        custom = json.loads(args.config.read_text(encoding="utf-8"))
        config.update(custom)
    if args.fill_threshold is not None:
        config["fill_threshold"] = args.fill_threshold

    answer_key = load_answer_key(args.answer_key)
    sheet_paths = list_sheet_images(args.input_dir)

    results = []
    annotated_images = {}
    student_rows: List[Dict[str, Any]] = []

    for idx, path in enumerate(sheet_paths, start=1):
        img = load_image(path)
        student_id = path.stem
        res, annotated = grade_sheet(
            bgr_image=img,
            answer_key=answer_key,
            student_id=student_id,
            source_file=path.name,
            config=config,
        )
        results.append(res)
        annotated_images[f"{idx:02d}_{path.stem}"] = annotated

        row = asdict(res)
        row.pop("questions", None)
        row["review_reasons"] = "; ".join(res.review_reasons)
        student_rows.append(row)

    item_analysis = compute_item_analysis(results, answer_key)
    review_queue = results_to_review_queue(results)

    save_grading_outputs(
        output_dir=args.output_dir,
        student_rows=student_rows,
        item_analysis_rows=item_analysis,
        review_queue=review_queue,
        annotated_images=annotated_images,
    )

    avg_score = (
        sum(r.score_percent for r in results) / len(results) if results else 0.0
    )
    print(f"Graded sheets:     {len(results)}")
    print(f"Class average:     {avg_score:.2f}%")
    print(f"Flagged for review:{len(review_queue)}")
    print(f"Outputs written to:{args.output_dir}")


if __name__ == "__main__":
    main()
