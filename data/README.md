Place your dataset here.

Classification layout (recommended):
- data/
  - train/<class>/*.jpg
  - val/<class>/*.jpg
  - test/<class>/*.jpg

If you only have a single folder per class, use tools/split_dataset.py to create train/val/test splits.

Detection layout (YOLO format):
- data/
  - images/train/*.jpg
  - images/val/*.jpg
  - labels/train/*.txt
  - labels/val/*.txt
  - data.yaml (with names and paths)
