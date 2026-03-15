from pathlib import Path
import json
import torch
import torch.nn as nn
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "waste_cls_best.pt"
CLASSES_PATH = ROOT / "models" / "classes.json"
ONNX_PATH = ROOT / "models" / "waste_cls.onnx"


def build_model(num_classes: int):
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = models.mobilenet_v3_small(weights=weights)
    in_feats = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_feats, num_classes)
    return model


def main():
    if not MODEL_PATH.exists() or not CLASSES_PATH.exists():
        raise SystemExit("Train first to create models/waste_cls_best.pt and models/classes.json")

    class_names = json.loads(CLASSES_PATH.read_text())
    num_classes = len(class_names)

    model = build_model(num_classes)
    chk = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(chk["model"])
    model.eval()

    dummy = torch.randn(1, 3, 224, 224)
    dynamic_axes = {"input": {0: "batch"}, "logits": {0: "batch"}}

    torch.onnx.export(
        model,
        dummy,
        ONNX_PATH.as_posix(),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=17,
    )
    print(f"Exported ONNX: {ONNX_PATH}")


if __name__ == "__main__":
    main()
