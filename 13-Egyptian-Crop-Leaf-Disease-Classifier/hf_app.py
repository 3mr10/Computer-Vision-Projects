from pathlib import Path
import numpy as np
from PIL import Image


def predict_leaf(image: Image.Image):
    import torch
    from torchvision import models

    weights_path = Path("outputs/leaf_cnn_head.pt")
    if not weights_path.exists():
        return {"error_missing_weights.pt": 1.0}

    ckpt = torch.load(weights_path, map_location="cpu")
    classes = ckpt.get("classes", ["healthy", "diseased"])
    backbone = ckpt.get("backbone", "mobilenet_v2")

    if backbone == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
        preprocess = models.ResNet18_Weights.DEFAULT.transforms()
    else:
        model = models.mobilenet_v2(weights=None)
        model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, len(classes))
        preprocess = models.MobileNet_V2_Weights.DEFAULT.transforms()

    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    x = preprocess(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1).squeeze(0).numpy()

    return {cls: float(np.round(p, 4)) for cls, p in zip(classes, probs)}


def main() -> None:
    import gradio as gr

    demo = gr.Interface(
        fn=predict_leaf,
        inputs=gr.Image(type="pil", label="Upload Crop Leaf Photo"),
        outputs=gr.Label(num_top_classes=3, label="Diagnosis"),
        title="Egyptian Crop Leaf-Disease Classifier",
        description="Transfer-learned CNN diagnosis (upload a tomato or date-palm leaf photo).",
    )
    demo.launch()


if __name__ == "__main__":
    main()
