"""
Split a raw dataset organized as data/raw/<class>/*.jpg into train/val/test with ratios.
Usage:
  python tools/split_dataset.py --src data/raw --dst data --train 0.7 --val 0.15 --test 0.15
"""
from pathlib import Path
import shutil
import random
import argparse


def split_dataset(src: Path, dst: Path, train=0.7, val=0.15, test=0.15, seed=42):
    assert abs(train + val + test - 1.0) < 1e-6, "Ratios must sum to 1.0"
    random.seed(seed)

    for cls_dir in sorted([p for p in src.iterdir() if p.is_dir()]):
        cls = cls_dir.name
        images = [p for p in cls_dir.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}]
        random.shuffle(images)
        n = len(images)
        n_train = int(n * train)
        n_val = int(n * val)
        n_test = n - n_train - n_val
        splits = {
            'train': images[:n_train],
            'val': images[n_train:n_train+n_val],
            'test': images[n_train+n_val:]
        }
        for split, paths in splits.items():
            out_dir = dst / split / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            for p in paths:
                shutil.copy2(p, out_dir / p.name)
        print(f"Class {cls}: train={n_train} val={n_val} test={n_test}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', type=Path, required=True, help='Source raw dataset folder (per-class subfolders)')
    ap.add_argument('--dst', type=Path, required=True, help='Destination dataset root (with train/val/test)')
    ap.add_argument('--train', type=float, default=0.7)
    ap.add_argument('--val', type=float, default=0.15)
    ap.add_argument('--test', type=float, default=0.15)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    split_dataset(args.src, args.dst, args.train, args.val, args.test, args.seed)


if __name__ == '__main__':
    main()
