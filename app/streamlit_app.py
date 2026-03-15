import json
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "waste_cls_best.pt"
CLASSES_PATH = ROOT / "models" / "classes.json"


@st.cache_resource
def load_model_and_classes():
    with open(CLASSES_PATH, "r") as f:
        class_names = json.load(f)
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = models.mobilenet_v3_small(weights=weights)
    in_feats = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_feats, len(class_names))
    chk = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(chk["model"])
    model.eval()
    return model, class_names


def get_tf(img_size=224):
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


st.set_page_config(page_title="Waste Segregation Classifier", page_icon="♻️")
st.title("♻️ AI-Based Waste Segregation")
st.caption("Upload an image to classify the waste category.")

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", use_column_width=True)

    model, class_names = load_model_and_classes()
    x = get_tf()(image).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        probs = logits.softmax(dim=1).squeeze(0).tolist()

    ranked = sorted(zip(class_names, probs), key=lambda t: t[1], reverse=True)
    # Friendly labels and disposal tips
    friendly = {
        "O": ("Organic", "Dispose in the organic/compost bin. Avoid plastics or metals in this bin."),
        "R": ("Recyclable", "Rinse and place in the recyclables bin. Check local rules for plastics and metals."),
    }

    st.subheader("Predictions")
    for cls, p in ranked[:5]:
        label, _ = friendly.get(cls, (cls, None))
        st.write(f"{label}: {p:.3f}")

    # Top-1 recommendation with tip
    top_cls, top_p = ranked[0]
    top_label, top_tip = friendly.get(top_cls, (top_cls, None))
    st.markdown(f"**Top class:** {top_label} ({top_p:.2%})")
    if top_tip:
        st.info(top_tip)
