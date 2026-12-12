# Weather image classification: Vision Transformer vs YOLO26

Classifies a photo into 11 weather types (dew, fogsmog, frost, glaze, hail, lightning, rain, rainbow, rime,
sandstorm, snow) plus a `not_weather` class that rejects unrelated images (documents, indoor scenes, objects).
Two models are compared: a pretrained **DINOv2 Vision Transformer** (accurate) and a small **YOLO26** classifier (fast, edge-friendly).

## Results (held-out test images, same 70/15/15 split for every model)

| Model | Classes | Test accuracy | Size | Time per image (CPU) |
|---|---|---|---|---|
| DINOv2-base, frozen backbone + trained head | 11 | 93.3% | ~350 MB | ~160 ms |
| YOLO26n-cls | 11 | 91.2% | 6 MB | ~4 ms |
| YOLO26n-cls with `not_weather` | 12 | 92.5% | 6 MB | ~5 ms |

Weakest classes for every model: frost, glaze, rime, snow (they look alike). The ViT batch-size sweep (16 to 128)
changed validation macro-F1 by only 0.002.

## Files
- `vit_finetune_colab.ipynb`, `weather_vit_colab.ipynb`: fine-tune a ViT (DINOv3, or DINOv2 as fallback) in Google Colab.
- `weather_vit_batch_sweep.ipynb`: same, trained once per batch size.
- `train_weather_local.py`: CPU-only version (frozen ViT features + trained head, batch-size sweep).
- `train_yolo26_weather.py`, `sweep_yolo26.py`: train YOLO26 (optionally with `--other DIR` for the `not_weather` class) and sweep learning rate / batch size.
- `test_vit_weather.py`: classify images or evaluate the ViT.
- `edge/web`: the React web app and the ONNX model it runs. `edge/`: Python inference (`infer.py`) and an optional FastAPI server.

## Web app (runs entirely in the browser)
Upload or take a photo and get the weather type with a short description. The YOLO26 model runs in the
browser with ONNX Runtime Web (WebAssembly), so the photo never leaves your device and no server is needed.
It is deployed to GitHub Pages by `.github/workflows/pages.yml`.

Run it locally:
```
cd edge/web
npm install
npm run dev        # development server
npm run build      # static site in edge/web/dist
```
Tested in Microsoft Edge: 92.5% on 240 test photos, the same as the Python model, about 40 ms per photo.

`edge/app.py` + `edge/infer.py` are an optional Python version (FastAPI + ONNX Runtime) for a server or a Raspberry Pi.

## Data
The datasets are not included. Train with a folder of images with one subfolder per class.
This is a student project and the models only know the kinds of images they were trained on.
