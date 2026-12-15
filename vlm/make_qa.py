"""Turn VisDrone box labels into question/answer pairs for training a vision-language model.

Input : the YOLO-format labels Ultralytics writes when it downloads VisDrone
        (<root>/images/<split>/*.jpg and <root>/labels/<split>/*.txt, one "class cx cy w h" line per object,
        coordinates normalised to 0..1).
Output: a JSONL file, one line per question: {"image": ..., "question": ..., "answer": ..., "type": ...}

The answers come from the ground-truth boxes, so no one has to write them by hand.

    python vlm/make_qa.py --root /content/datasets/VisDrone --split train --out train.jsonl
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
PLURAL = {"pedestrian": "pedestrians", "people": "people", "bicycle": "bicycles", "car": "cars", "van": "vans",
          "truck": "trucks", "tricycle": "tricycles", "awning-tricycle": "awning-tricycles", "bus": "buses",
          "motor": "motorcycles"}
VEHICLES = {"car", "van", "truck", "bus", "motor", "tricycle", "awning-tricycle"}
REGIONS = {"left": lambda x, y: x < 0.5, "right": lambda x, y: x >= 0.5,
           "top": lambda x, y: y < 0.5, "bottom": lambda x, y: y >= 0.5}


def read_labels(path):
    """[(class_name, cx, cy), ...] for one image."""
    objs = []
    if path.exists():
        for line in path.read_text().splitlines():
            p = line.split()
            if len(p) >= 5 and 0 <= int(p[0]) < len(NAMES):
                objs.append((NAMES[int(p[0])], float(p[1]), float(p[2])))
    return objs


def noun(n, name):
    if n == 1:
        return f"1 {'person' if name == 'people' else name}"
    return f"{n} {PLURAL[name]}"


def make_questions(objs, rng):
    """Return a list of (type, question, answer) for one image. Counts are exact, so keep questions answerable."""
    counts = Counter(n for n, _, _ in objs)
    qa = []

    # 1. how many of one class (always the classes that are present, plus one that is absent)
    present = [n for n in NAMES if counts[n]]
    absent = [n for n in NAMES if not counts[n]]
    for n in rng.sample(present, min(3, len(present))):
        qa.append(("count", f"How many {PLURAL[n]} are in the image?", str(counts[n])))
    if absent:
        n = rng.choice(absent)
        qa.append(("count", f"How many {PLURAL[n]} are in the image?", "0"))

    # 2. yes/no presence, balanced between present and absent
    if present:
        n = rng.choice(present)
        qa.append(("exists", f"Is there a {n} in the image?", "Yes"))
    if absent:
        n = rng.choice(absent)
        qa.append(("exists", f"Is there a {n} in the image?", "No"))

    # 3. totals and the dominant class
    if objs:
        top = counts.most_common()
        if len(top) == 1 or top[0][1] > top[1][1]:   # skip ties: the answer would be ambiguous
            qa.append(("most_common", "What is the most common object in the image?", top[0][0]))
        veh = sum(c for n, c in counts.items() if n in VEHICLES)
        qa.append(("count", "How many vehicles are in the image?", str(veh)))
    else:
        qa.append(("count", "How many vehicles are in the image?", "0"))

    # 4. location: count of one class in one half of the image
    if present:
        n = rng.choice(present)
        region = rng.choice(list(REGIONS))
        k = sum(1 for m, x, y in objs if m == n and REGIONS[region](x, y))
        qa.append(("region_count", f"How many {PLURAL[n]} are in the {region} half of the image?", str(k)))

    # 5. short description
    if objs:
        parts = [noun(c, n) for n, c in counts.most_common(4)]
        qa.append(("describe", "Describe the objects in this drone image.",
                   "The image shows " + ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1] + "."))
    else:
        qa.append(("describe", "Describe the objects in this drone image.", "The image shows no tracked objects."))
    return qa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dataset folder that contains images/ and labels/")
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N images (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    root = Path(a.root)
    images = sorted((root / "images" / a.split).glob("*.jpg"))
    if a.limit:
        images = images[: a.limit]
    if not images:
        raise SystemExit(f"no images in {root / 'images' / a.split}")
    rng = random.Random(a.seed)
    n = 0
    with open(a.out, "w", encoding="utf8") as f:
        for img in images:
            objs = read_labels(root / "labels" / a.split / (img.stem + ".txt"))
            for typ, q, ans in make_questions(objs, rng):
                f.write(json.dumps({"image": str(img), "question": q, "answer": ans, "type": typ}) + "\n")
                n += 1
    print(f"{len(images)} images -> {n} questions in {a.out}")


if __name__ == "__main__":
    main()
