import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "waste_cls_best.pt"
CLASSES_PATH = ROOT / "models" / "classes.json"


def get_tf(img_size=224):
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def load_model(num_classes):
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = models.mobilenet_v3_small(weights=weights)
    in_feats = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_feats, num_classes)
    return model


def main(image_path: str):
    with open(CLASSES_PATH, "r") as f:
        class_names = json.load(f)
    model = load_model(len(class_names))
    chk = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(chk["model"])
    model.eval()

    tf = get_tf()
    img = Image.open(image_path).convert("RGB")
    x = tf(img).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        probs = logits.softmax(dim=1).squeeze(0).tolist()

    ranked = sorted(zip(class_names, probs), key=lambda t: t[1], reverse=True)
    print("Top predictions:")
    for cls, p in ranked[:5]:
        print(f"{cls}: {p:.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python src/predict.py <path_to_image>")
        sys.exit(1)
    main(sys.argv[1])
