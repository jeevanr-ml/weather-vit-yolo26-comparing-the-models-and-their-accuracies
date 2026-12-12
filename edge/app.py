"""Weather classifier API (YOLO26 ONNX, CPU) + the built React page.

    python -m uvicorn app:app --app-dir edge --host 0.0.0.0 --port 8003

API (interactive docs at /docs):
    GET  /api/health    -> {"status": "ok", "model": ..., "classes": 11}
    GET  /api/classes   -> ["dew", ...]
    POST /api/predict   -> multipart field "file" (image) -> {"top": [{"label", "prob"}], "ms": ...}
The React app (edge/web) is served at / once built with `npm run build`.
"""
import io
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from infer import preprocess, softmax

HERE = Path(__file__).parent
MODEL_NAME = "weather_yolo26n.onnx"
session = ort.InferenceSession(str(HERE / MODEL_NAME), providers=["CPUExecutionProvider"])
INPUT = session.get_inputs()[0].name
LABELS = json.loads((HERE / "labels.json").read_text())
MAX_BYTES = 25 * 1024 * 1024
DIST = HERE / "web" / "dist"

app = FastAPI(title="Weather classifier", version="1.0")


@app.get("/api/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "classes": len(LABELS)}


@app.get("/api/classes")
def classes():
    return LABELS


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 25 MB.")
    try:
        x = preprocess(io.BytesIO(data))
    except Exception:
        raise HTTPException(400, "That file could not be read as an image.")
    start = time.perf_counter()
    out = session.run(None, {INPUT: x})[0][0]
    probs = out if abs(out.sum() - 1) < 1e-3 else softmax(out)
    ms = (time.perf_counter() - start) * 1000
    top = np.argsort(probs)[::-1][:3]
    return {"top": [{"label": LABELS[i], "prob": float(probs[i])} for i in top], "ms": ms}


if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="web")
else:
    @app.get("/", response_class=HTMLResponse)
    def missing_build():
        return "<p>The web page is not built yet. In edge/web run <code>npm install</code> then <code>npm run build</code>. API docs: <a href='/docs'>/docs</a></p>"
