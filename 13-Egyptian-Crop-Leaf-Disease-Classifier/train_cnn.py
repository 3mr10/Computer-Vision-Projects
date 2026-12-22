import argparse
import json
from pathlib import Path

from helpers import discover_classes, load_split_samples, split_samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Week 12 Transfer Learning: frozen pretrained backbone + new classification head."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/leaves"), help="Dataset root with class folders.")
    parser.add_argument("--backbone", type=str, default="mobilenet_v2", choices=["mobilenet_v2", "resnet18"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights-out", type=Path, default=Path("outputs/leaf_cnn_head.pt"))
    parser.add_argument("--output-json", type=Path, default=Path("outputs/cnn_metrics.json"))
    return parser.parse_args()


def _build_backbone(name: str, num_classes: int):
    import torch.nn as nn
    from torchvision import models

    if name == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT
        model = models.mobilenet_v2(weights=weights)
        for p in model.features.parameters():
            p.requires_grad = False
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model, weights.transforms()

    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    for name_p, p in model.named_parameters():
        if not name_p.startswith("fc."):
            p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model, weights.transforms()


def main() -> None:
    args = parse_args()
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, Dataset
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch/torchvision not installed. Install with: pip install -r requirements-cnn.txt"
        ) from exc

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    classes = discover_classes(args.data_dir)
    label_to_idx = {c: i for i, c in enumerate(classes)}
    samples = load_split_samples(args.data_dir)
    train_s, val_s = split_samples(samples, val_ratio=args.val_ratio, seed=args.seed)

    model, preprocess = _build_backbone(args.backbone, num_classes=len(classes))
    model.to(device)

    class LeafDataset(Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            item = self.items[idx]
            img = Image.open(item.path).convert("RGB")
            return preprocess(img), label_to_idx[item.label]

    train_loader = DataLoader(LeafDataset(train_s), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(LeafDataset(val_s), batch_size=args.batch_size, shuffle=False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                preds = model(x).argmax(dim=1)
                correct += int((preds == y).sum().item())
                total += int(y.numel())

        acc = correct / max(1, total)
        best_acc = max(best_acc, acc)
        print(f"Epoch {epoch}/{args.epochs} - val_acc: {acc*100:.2f}%")

    args.weights_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": classes, "backbone": args.backbone}, args.weights_out)

    metrics = {
        "model": f"transfer_{args.backbone}",
        "classes": classes,
        "accuracy": round(best_acc, 4),
        "accuracy_pct": round(best_acc * 100.0, 2),
        "epochs": args.epochs,
        "device": str(device),
        "weights_path": str(args.weights_out),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved weights: {args.weights_out}")
    print(f"Saved metrics: {args.output_json}")


if __name__ == "__main__":
    main()
