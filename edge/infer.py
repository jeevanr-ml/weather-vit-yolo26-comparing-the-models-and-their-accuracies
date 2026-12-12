"""Weather classifier for edge devices. Needs only: pip install onnxruntime numpy pillow

    python infer.py photo.jpg [more.jpg ...]          classify images
    python infer.py --eval TEST_DIR                   accuracy + speed on a folder with one subfolder per class
    python infer.py --bench                           speed only (random input)
    add --threads N to match the device's cores
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

HERE = Path(__file__).parent
SIZE = 224


def preprocess(path):
    """Same as training: shorter side to 224, centre crop, RGB, scale to 0..1, NCHW."""
    image = ImageOps.exif_transpose(Image.open(path))
    if image.format == "JPEG":
        image.draft("RGB", (SIZE * 2, SIZE * 2))      # decode large JPEGs cheaply
    image = image.convert("RGB")
    w, h = image.size
    scale = SIZE / min(w, h)
    image = image.resize((max(SIZE, round(w * scale)), max(SIZE, round(h * scale))), Image.BILINEAR)
    w, h = image.size
    left, top = (w - SIZE) // 2, (h - SIZE) // 2
    image = image.crop((left, top, left + SIZE, top + SIZE))
    return (np.asarray(image, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="*")
    parser.add_argument("--model", default=str(HERE / "weather_yolo26n.onnx"))
    parser.add_argument("--labels", default=str(HERE / "labels.json"))
    parser.add_argument("--eval")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    options = ort.SessionOptions()
    if args.threads:
        options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(args.model, options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    labels = json.loads(Path(args.labels).read_text())

    def run(x):
        out = session.run(None, {name: x})[0][0]
        return out if abs(out.sum() - 1) < 1e-3 else softmax(out)

    if args.bench:
        x = np.random.rand(1, 3, SIZE, SIZE).astype(np.float32)
        for _ in range(10):
            run(x)
        times = []
        for _ in range(100):
            t = time.perf_counter(); run(x); times.append((time.perf_counter() - t) * 1000)
        print(f"model only: median {np.median(times):.1f} ms, p95 {np.percentile(times, 95):.1f} ms ({1000 / np.median(times):.0f} img/s)")
    if args.eval:
        right = total = 0
        load_ms, model_ms = [], []
        for folder in sorted(Path(args.eval).iterdir()):
            for f in sorted(folder.glob("*")):
                t = time.perf_counter(); x = preprocess(f); load_ms.append((time.perf_counter() - t) * 1000)
                t = time.perf_counter(); p = run(x); model_ms.append((time.perf_counter() - t) * 1000)
                right += labels[int(p.argmax())] == folder.name
                total += 1
        print(f"accuracy {right / total:.3f} on {total} images | per image: load+resize {np.median(load_ms):.1f} ms, "
              f"model {np.median(model_ms):.1f} ms (medians)")
    for path in args.images:
        p = run(preprocess(path))
        top = np.argsort(p)[::-1][:3]
        print(path, "->", ", ".join(f"{labels[i]} {p[i] * 100:.1f}%" for i in top))


if __name__ == "__main__":
    main()
