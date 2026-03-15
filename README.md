# AI-Based Waste Segregation System

This project provides a ready-to-train baseline for classifying waste images into categories using transfer learning (MobileNetV3). It also includes a simple Streamlit app for image upload and prediction. For multiple items per image, you can switch to the YOLOv8 detection path.

## Folder layout
- `data/` — Put your dataset here (see `data/README.md`).
- `src/train_classifier.py` — Train a classifier with transfer learning.
- `src/predict.py` — Classify a single image using the trained model.
- `app/streamlit_app.py` — Web UI for uploading an image and seeing predictions.
- `tools/split_dataset.py` — Helper to split raw dataset into train/val/test.
- `models/` — Saved model weights and classes.

## Quickstart (Windows PowerShell)
1. Create and activate a virtual environment
```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
```
2. Install dependencies
```powershell
pip install -r requirements.txt
```
3. Prepare data
- Option A: Organize images as `data/train|val|test/<class>/*.jpg`.
- Option B: If you have `data/raw/<class>/*.jpg`, split it:
```powershell
python tools/split_dataset.py --src data/raw --dst data --train 0.7 --val 0.15 --test 0.15
```
4. Train
```powershell
python src/train_classifier.py
```
5. Predict on an image
```powershell
python src/predict.py path\to\image.jpg
```
6. Run the Streamlit app
```powershell
streamlit run app/streamlit_app.py
```

## Tips
- Start with 6 classes: paper, plastic, metal, glass, organic, e-waste. Aim for 500–1,000 images per class.
- Tweak hyperparameters via environment variables: `BATCH_SIZE`, `EPOCHS`, `LR`, `IMG_SIZE`, `NUM_WORKERS`, `FREEZE_EPOCHS`.
- GPU recommended. If using CPU, reduce batch size and increase epochs.

## Object detection (optional)
If your images contain multiple waste items, use YOLOv8.
1. Install Ultralytics (already in requirements).
2. Prepare YOLO-format dataset and a `data.yaml` file.
3. Train
```powershell
yolo detect train model=yolov8n.pt data=data.yaml imgsz=640 epochs=100
```
4. Inference
```powershell
yolo detect predict model=runs/detect/train/weights/best.pt source=path\to\image.jpg
```

## License
This repo is for educational use. Ensure your dataset usage complies with its license.
