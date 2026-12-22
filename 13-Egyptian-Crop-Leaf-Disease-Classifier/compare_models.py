import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare kNN classical baseline vs transfer-learned CNN.")
    parser.add_argument("--knn-metrics", type=Path, default=Path("outputs/knn_metrics.json"))
    parser.add_argument("--cnn-metrics", type=Path, default=Path("outputs/cnn_metrics.json"))
    parser.add_argument("--output-json", type=Path, default=Path("outputs/comparison.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    knn = json.loads(args.knn_metrics.read_text(encoding="utf-8"))
    cnn = json.loads(args.cnn_metrics.read_text(encoding="utf-8"))

    knn_acc = float(knn["accuracy_pct"])
    cnn_acc = float(cnn["accuracy_pct"])
    delta_pp = round(cnn_acc - knn_acc, 2)

    summary = {
        "knn_model": knn.get("model", "knn_color_texture"),
        "knn_accuracy_pct": knn_acc,
        "cnn_model": cnn.get("model", "transfer_cnn"),
        "cnn_accuracy_pct": cnn_acc,
        "accuracy_delta_pp": delta_pp,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"kNN baseline: {knn_acc:.2f}%")
    print(f"Transfer CNN: {cnn_acc:.2f}%")
    print(f"Delta:        {delta_pp:+.2f} percentage points")


if __name__ == "__main__":
    main()
