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
- `edge/`: ONNX model, `infer.py` (needs only onnxruntime, numpy, pillow) and a FastAPI + React web page (`edge/web`).

## Run the web page
```
pip install fastapi uvicorn python-multipart onnxruntime pillow numpy
cd edge/web && npm install && npm run build && cd ../..
python -m uvicorn app:app --app-dir edge --host 0.0.0.0 --port 8003
```
Open http://localhost:8003 (API docs at /docs).

## Data
The datasets are not included. Train with a folder of images with one subfolder per class.
This is a student project and the models only know the kinds of images they were trained on.
