"""Write data/manifest.csv: one row per image with its class, content hash and train/val/test split.

The manifest is small enough for git. The images themselves are stored elsewhere (see data/README.md);
data/fetch_data.py checks downloaded images against this file, so a model can always be traced to exact data.

    python data/make_manifest.py --weather PATH_TO_WEATHER_DATASET --other PATH_TO_NOT_WEATHER_IMAGES
"""
import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

SEED = 42
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect(weather, other):
    """Same rules as train_yolo26_weather.py: skip exact duplicates, class = folder name."""
    rows, seen = [], set()
    for folder, forced, base in [(weather, None, weather), (other, "not_weather", other)]:
        if not folder:
            continue
        for p in sorted(Path(folder).rglob("*")):
            if p.suffix.lower() not in EXTS:
                continue
            digest = hashlib.md5(p.read_bytes()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            rel = p.relative_to(base).as_posix()
            rows.append({"path": (f"not_weather/{rel}" if forced else rel), "class": forced or p.parent.name,
                         "md5": digest, "size": p.stat().st_size})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weather", required=True)
    parser.add_argument("--other")
    parser.add_argument("--out", default="data/manifest.csv")
    args = parser.parse_args()

    rows = collect(args.weather, args.other)
    classes = sorted({r["class"] for r in rows})
    labels = np.array([classes.index(r["class"]) for r in rows])
    idx = np.arange(len(rows))
    train_i, rest_i = train_test_split(idx, test_size=0.30, stratify=labels, random_state=SEED)
    val_i, test_i = train_test_split(rest_i, test_size=0.50, stratify=labels[rest_i], random_state=SEED)
    for name, part in [("train", train_i), ("val", val_i), ("test", test_i)]:
        for i in part:
            rows[i]["split"] = name
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "split", "md5", "size"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} images -> {args.out}", dict(Counter(r["split"] for r in rows)))


if __name__ == "__main__":
    main()
