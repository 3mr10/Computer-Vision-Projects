import argparse
import json
from pathlib import Path

from helpers import (
    discover_classes,
    evaluate_knn_baseline,
    load_split_samples,
    split_samples,
    train_knn_baseline,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Week 11 Classical Baseline: HSV color + gradient/Laplacian texture features + kNN."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/leaves"), help="Dataset root with class folders.")
    parser.add_argument("--k", type=int, default=3, help="Number of neighbors for kNN.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output-json", type=Path, default=Path("outputs/knn_metrics.json"), help="Metrics output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    classes = discover_classes(args.data_dir)
    samples = load_split_samples(args.data_dir)
    train_s, val_s = split_samples(samples, val_ratio=args.val_ratio, seed=args.seed)

    model = train_knn_baseline(train_s, n_neighbors=args.k)
    metrics = evaluate_knn_baseline(model, val_s, classes=classes)
    metrics["classes"] = classes
    metrics["train_samples"] = len(train_s)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Classes:       {classes}")
    print(f"Train/Val:     {len(train_s)}/{len(val_s)}")
    print(f"kNN Accuracy:  {metrics['accuracy_pct']:.2f}%")
    print(f"Saved metrics: {args.output_json}")


if __name__ == "__main__":
    main()
