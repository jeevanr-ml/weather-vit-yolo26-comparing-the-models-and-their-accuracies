"""Train YOLO26 (classification) on the weather images.

Builds weather_yolo/{train,val,test}/<class>/ with the same 70/15/15 split and duplicate removal
as the ViT scripts (files are hard-linked, so almost no extra disk space), then trains.

Usage:  python train_yolo26_weather.py                  (yolo26n-cls, 30 epochs)
        python train_yolo26_weather.py --model yolo26s-cls.pt --epochs 50 --batch 32
"""
import argparse
import hashlib
import os
import shutil
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

SEED = 42


def build_split(source, target, other=None, other_name="not_weather"):
    """`other`: optional folder of images that all belong to one extra class (default name not_weather)."""
    paths, names, seen = [], [], set()
    sources = [(source, None)] + ([(other, other_name)] if other else [])
    for folder, forced_name in sources:
        for p in sorted(Path(folder).rglob("*")):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            digest = hashlib.md5(p.read_bytes()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            paths.append(p)
            names.append(forced_name or p.parent.name)
    labels = np.array([sorted(set(names)).index(n) for n in names])
    idx = np.arange(len(paths))
    train_i, rest_i = train_test_split(idx, test_size=0.30, stratify=labels, random_state=SEED)
    val_i, test_i = train_test_split(rest_i, test_size=0.50, stratify=labels[rest_i], random_state=SEED)
    for split, rows in [("train", train_i), ("val", val_i), ("test", test_i)]:
        for i in rows:
            dest = Path(target) / split / names[i] / f"{i}_{paths[i].name}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(paths[i], dest)
            except OSError:
                shutil.copy2(paths[i], dest)
    print(f"Split built in {target}: train {len(train_i)}, val {len(val_i)}, test {len(test_i)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=r"C:\Users\jeeva\Desktop\weatherclassfication_dataset\dataset")
    parser.add_argument("--other", help="folder of non-weather images, added as an extra class named not_weather")
    parser.add_argument("--split-dir", default="weather_yolo")
    parser.add_argument("--model", default="yolo26n-cls.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--fraction", type=float, default=1.0, help="share of training images to use (for quick tests)")
    parser.add_argument("--name", default="weather_yolo26")
    args = parser.parse_args()

    split_dir = Path(args.split_dir).resolve()
    if not (split_dir / "train").exists():
        build_split(args.data, split_dir, args.other)

    from ultralytics import YOLO
    model = YOLO(args.model)           # pretrained ImageNet weights
    model.train(data=str(split_dir), epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
                fraction=args.fraction, cache="ram", workers=4, device="cpu", seed=SEED,
                project=str(Path("runs").resolve()), name=args.name, exist_ok=True, plots=True)
    metrics = YOLO(Path("runs") / args.name / "weights" / "best.pt").val(
        data=str(split_dir), split="test", imgsz=args.imgsz, device="cpu")
    print(f"TEST top-1 accuracy: {metrics.top1:.3f}   top-5: {metrics.top5:.3f}")


if __name__ == "__main__":
    main()
