"""Train a weather classifier on this PC (CPU) with a frozen pretrained Vision Transformer.

Step 1: every image goes through the frozen ViT once; the features are cached on disk.
Step 2: only the small classification layer is trained on the cached features, once per batch size.
Step 3: the best batch size (by validation macro-F1) is tested once and the model is saved in
        Hugging Face format (loadable with AutoModelForImageClassification, like main.py does).

Usage:  python train_weather_local.py
        python train_weather_local.py --model facebook/dinov2-small   (about 4x faster)
"""
import argparse
import copy
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torchvision import transforms as T
from transformers import AutoImageProcessor, AutoModel, AutoModelForImageClassification

parser = argparse.ArgumentParser()
parser.add_argument("--data", default=r"C:\Users\jeeva\Desktop\weatherclassfication_dataset\dataset")
parser.add_argument("--model", default="facebook/dinov2-base")
parser.add_argument("--out", default="weather_local")
parser.add_argument("--batch-sizes", type=int, nargs="+", default=[16, 32, 64, 128])
parser.add_argument("--epochs", type=int, default=40)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--limit", type=int, default=0, help="use only this many images per class (for quick tests)")
parser.add_argument("--workers", type=int, default=4)
args = parser.parse_args()

SEED = 42
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(SEED)
np.random.seed(SEED)

# ---------------------------------------------------------------- data (same rules as the Colab notebook)
paths, names, seen, duplicates = [], [], set(), 0
per_class = {}
for p in sorted(Path(args.data).rglob("*")):
    if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        continue
    if args.limit and per_class.get(p.parent.name, 0) >= args.limit:
        continue
    digest = hashlib.md5(p.read_bytes()).hexdigest()
    if digest in seen:
        duplicates += 1
        continue
    seen.add(digest)
    per_class[p.parent.name] = per_class.get(p.parent.name, 0) + 1
    paths.append(str(p))
    names.append(p.parent.name)
classes = sorted(set(names))
label2id = {c: i for i, c in enumerate(classes)}
id2label = {i: c for c, i in label2id.items()}
labels = np.array([label2id[n] for n in names])
print(f"{len(paths)} images, {duplicates} exact duplicates removed, {len(classes)} classes: {classes}")

idx = np.arange(len(paths))
train_i, rest_i = train_test_split(idx, test_size=0.30, stratify=labels, random_state=SEED)
val_i, test_i = train_test_split(rest_i, test_size=0.50, stratify=labels[rest_i], random_state=SEED)
print("train / val / test:", len(train_i), len(val_i), len(test_i))

# ---------------------------------------------------------------- step 1: features from the frozen ViT
tag = args.model.split("/")[-1] + (f"_limit{args.limit}" if args.limit else "")
cache = out / f"features_{tag}.npz"
processor = AutoImageProcessor.from_pretrained(args.model)
if cache.exists():
    features = np.load(cache)["features"]
    print("Loaded cached features:", features.shape)
else:
    transform = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                           T.Normalize(processor.image_mean, processor.image_std)])

    def load(i):
        image = Image.open(paths[i])
        if image.format == "JPEG":
            image.draft("RGB", (512, 512))      # decode big JPEGs at reduced size: much faster
        return transform(ImageOps.exif_transpose(image).convert("RGB"))

    backbone = AutoModel.from_pretrained(args.model, dtype=torch.float32).eval()
    skip = 1 + getattr(backbone.config, "num_register_tokens", 0)
    chunks, start = [], time.time()
    pool = ThreadPoolExecutor(args.workers)
    with torch.inference_mode():
        for n, first in enumerate(range(0, len(paths), 32), 1):
            x = torch.stack(list(pool.map(load, range(first, min(first + 32, len(paths))))))
            tokens = backbone(pixel_values=x).last_hidden_state
            chunks.append(torch.cat([tokens[:, 0], tokens[:, skip:].mean(dim=1)], dim=1).numpy())
            done = min(n * 32, len(paths))
            if n % 10 == 0 or done == len(paths):
                rate = done / (time.time() - start)
                print(f"  features {done}/{len(paths)}  ({rate:.1f} img/s, ~{(len(paths) - done) / rate / 60:.0f} min left)", flush=True)
    features = np.concatenate(chunks)
    np.savez(cache, features=features)
    print("Saved features to", cache)

# ---------------------------------------------------------------- step 2: train the classification layer, once per batch size
X = torch.tensor(features, dtype=torch.float32)
y = torch.tensor(labels)
mean, std = X[train_i].mean(0), X[train_i].std(0) + 1e-6   # only used while training; folded into the head when saving
counts = np.bincount(labels[train_i], minlength=len(classes))
class_weights = torch.tensor(len(train_i) / (len(classes) * counts), dtype=torch.float32)


def predict(head, rows):
    head.eval()
    with torch.inference_mode():
        return head((X[rows] - mean) / std).argmax(1).numpy()


def run(batch_size):
    torch.manual_seed(SEED)
    head = nn.Linear(X.shape[1], len(classes))
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * int(np.ceil(len(train_i) / batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    best = {"f1": -1.0, "state": None, "epoch": 0}
    for epoch in range(1, args.epochs + 1):
        head.train()
        order = torch.tensor(train_i)[torch.randperm(len(train_i))]
        for s in range(0, len(order), batch_size):
            rows = order[s:s + batch_size]
            optimizer.zero_grad()
            criterion(head((X[rows] - mean) / std), y[rows]).backward()
            optimizer.step()
            scheduler.step()
        f1 = f1_score(labels[val_i], predict(head, val_i), average="macro")
        if f1 > best["f1"]:
            best.update(f1=f1, epoch=epoch, state=copy.deepcopy(head.state_dict()))
    return best


results, best_run = {}, {"f1": -1.0}
print("\nbatch size | best val macro-F1 | at epoch | seconds")
for batch_size in args.batch_sizes:
    start = time.time()
    best = run(batch_size)
    results[batch_size] = best["f1"]
    print(f"{batch_size:>10} | {best['f1']:>17.3f} | {best['epoch']:>8} | {time.time() - start:>7.1f}", flush=True)
    if best["f1"] > best_run["f1"]:
        best_run = {**best, "batch": batch_size}
print(f"\nBest batch size: {best_run['batch']} (val macro-F1 {best_run['f1']:.3f})")

# ---------------------------------------------------------------- step 3: test once, save
head = nn.Linear(X.shape[1], len(classes))
head.load_state_dict(best_run["state"])
guess = predict(head, test_i)
report = classification_report(labels[test_i], guess, labels=range(len(classes)), target_names=classes, digits=3, zero_division=0)
print("\nTEST SET (images never used for training or choosing the batch size)\n" + report)
(out / "test_report.txt").write_text(report, encoding="utf-8")
matrix = confusion_matrix(labels[test_i], guess, labels=range(len(classes)))
print("Confusion matrix (rows = true, columns = predicted):\n", classes, "\n", matrix)

# fold the standardisation into the layer so it works on raw features: w' = w/std, b' = b - sum(w*mean/std)
weight = head.weight.detach() / std
bias = head.bias.detach() - (head.weight.detach() * (mean / std)).sum(1)
model = AutoModelForImageClassification.from_pretrained(
    args.model, num_labels=len(classes), id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True, dtype=torch.float32)
if hasattr(model, "classifier") and model.classifier.weight.shape == weight.shape:
    with torch.no_grad():
        model.classifier.weight.copy_(weight)
        model.classifier.bias.copy_(bias)
    model.eval()
    eval_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                         T.Normalize(processor.image_mean, processor.image_std)])
    check = torch.stack([eval_tf(ImageOps.exif_transpose(Image.open(paths[i])).convert("RGB")) for i in test_i[:8]])
    with torch.inference_mode():
        saved_logits = model(pixel_values=check).logits.argmax(1).numpy()
    agree = (saved_logits == guess[:8]).mean()
    print(f"Saved-model check: {agree * 100:.0f}% of the first 8 test predictions match the trained head")
    target = out / "model"
    model.save_pretrained(target)
    processor.save_pretrained(target)
    (out / "labels.json").write_text(json.dumps(classes, indent=2))
    print("Saved Hugging Face model to", target.resolve())
else:
    print("This model has no ready-made classification class here; saving only the head.")
    torch.save({"weight": weight, "bias": bias, "classes": classes}, out / "head.pt")
