"""Checks run automatically on every push (see .github/workflows/pages.yml).

They guard the model that the website actually ships: if someone replaces the model or labels with a
broken or mismatched version, the checks fail and the site is NOT published.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "edge"))
from infer import preprocess, softmax  # noqa: E402

WEB_MODEL = ROOT / "edge" / "web" / "public" / "model"
SAMPLES = sorted((ROOT / "tests" / "samples").glob("*.jpg"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def session():
    return ort.InferenceSession(str(WEB_MODEL / "weather_yolo26n.onnx"), providers=["CPUExecutionProvider"])


@pytest.fixture(scope="module")
def labels():
    return json.loads((WEB_MODEL / "labels.json").read_text())


def classify(session, labels, path):
    out = session.run(None, {session.get_inputs()[0].name: preprocess(path)})[0][0]
    probs = out if abs(out.sum() - 1) < 1e-3 else softmax(out)
    return labels[int(probs.argmax())], float(probs.max()), probs


def test_website_and_python_copies_of_the_model_are_identical():
    assert sha(WEB_MODEL / "weather_yolo26n.onnx") == sha(ROOT / "edge" / "weather_yolo26n.onnx")
    assert (WEB_MODEL / "labels.json").read_text() == (ROOT / "edge" / "labels.json").read_text()


def test_labels_match_the_model_output(session, labels):
    assert session.get_outputs()[0].shape[-1] == len(labels) == 12
    assert "not_weather" in labels and len(set(labels)) == len(labels)


def test_input_shape_is_what_the_website_sends(session):
    assert session.get_inputs()[0].shape[1:] == [3, 224, 224]


def test_there_are_sample_images():
    assert len(SAMPLES) >= 6


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.name)
def test_sample_photo_gets_the_right_label(session, labels, path):
    expected = path.stem.rsplit("_", 1)[0]
    label, confidence, probs = classify(session, labels, path)
    assert label == expected, f"{path.name}: predicted {label} ({confidence:.2f}), expected {expected}"
    assert confidence > 0.8
    assert np.isclose(probs.sum(), 1.0, atol=1e-3)
