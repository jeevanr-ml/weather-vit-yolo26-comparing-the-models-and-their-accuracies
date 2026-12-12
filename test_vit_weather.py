"""Test the trained weather Vision Transformer (weather_local/model).

    python test_vit_weather.py photo.jpg [more.jpg ...]     classify images (top 3)
    python test_vit_weather.py --eval weather_yolo/test     accuracy on a folder with one subfolder per class
"""
import argparse
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForImageClassification

parser = argparse.ArgumentParser()
parser.add_argument("images", nargs="*")
parser.add_argument("--model", default="weather_local/model")
parser.add_argument("--eval")
args = parser.parse_args()

processor = AutoImageProcessor.from_pretrained(args.model)
model = AutoModelForImageClassification.from_pretrained(args.model).eval()
labels = model.config.id2label


def classify(paths):
    images = [ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in paths]
    with torch.inference_mode():
        return model(**processor(images=images, return_tensors="pt")).logits.softmax(1)


for path in args.images:
    p = classify([path])[0]
    top = p.topk(3)
    print(path, "->", ", ".join(f"{labels[i.item()]} {v.item() * 100:.1f}%" for v, i in zip(top.values, top.indices)))

if args.eval:
    files = [(f, d.name) for d in sorted(Path(args.eval).iterdir()) for f in sorted(d.glob("*"))]
    right, start = 0, time.time()
    for i in range(0, len(files), 16):
        batch = files[i:i + 16]
        guess = classify([f for f, _ in batch]).argmax(1)
        right += sum(labels[g.item()] == name for g, (_, name) in zip(guess, batch))
        print(f"\r{min(i + 16, len(files))}/{len(files)}", end="", flush=True)
    print(f"\naccuracy {right / len(files):.3f} on {len(files)} images ({(time.time() - start) / len(files) * 1000:.0f} ms per image on CPU)")
