"""promote() switches the model on a new git branch, and restores everything if the project tests fail.
Runs in a throw-away git repo, never in the real project."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "mlops"), str(ROOT / "edge"), str(ROOT / "data")]
import retrain  # noqa: E402


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL).stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for k, v in {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}.items():
        monkeypatch.setenv(k, v)
    files = {
        "edge/weather_yolo26n.onnx": b"old",
        "edge/web/public/model/weather_yolo26n.onnx": b"old",
        "edge/web/src/lib/config.js": 'export const MODEL_VERSION = import.meta.env.VITE_MODEL_VERSION || "v-old";\n',
        "mlops/baseline.json": "{}",
        "mlops/registry.json": json.dumps([{"version": "v-old"}]),
        "mlops/reports/r.md": "report",
        "tests/test_ok.py": "def test_ok():\n    pass\n",
    }
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content if isinstance(content, bytes) else content.encode())
    git(tmp_path, "init", "-q", "-b", "main"); git(tmp_path, "add", "."); git(tmp_path, "commit", "-q", "-m", "start")
    monkeypatch.setattr(retrain, "ROOT", tmp_path)
    monkeypatch.setattr(retrain, "EDGE", tmp_path / "edge")
    monkeypatch.setattr(retrain, "WEB_MODEL", tmp_path / "edge/web/public/model")
    monkeypatch.setattr(retrain, "CONFIG_JS", tmp_path / "edge/web/src/lib/config.js")
    monkeypatch.setattr(retrain, "REGISTRY", tmp_path / "mlops/registry.json")
    (tmp_path / "candidate.onnx").write_bytes(b"new")
    return tmp_path


CMP = {"test_images": 1000, "candidate_accuracy": 0.95, "current_accuracy": 0.92}
INFO = {"stamp": "20261231-000000", "feedback_used": 7, "manifest_md5": "abc"}


def test_promotion_updates_files_and_creates_a_branch(repo):
    assert retrain.promote(repo / "candidate.onnx", "v-new", CMP, [0.9, 0.95, 0.5], INFO, repo / "mlops/reports/r.md")
    assert (repo / "edge/weather_yolo26n.onnx").read_bytes() == b"new"
    assert (repo / "edge/web/public/model/weather_yolo26n.onnx").read_bytes() == b"new"
    assert (repo / "edge/archive/v-old.onnx").read_bytes() == b"old"           # rollback copy
    assert '"v-new"' in (repo / "edge/web/src/lib/config.js").read_text()
    assert [r["version"] for r in json.loads((repo / "mlops/registry.json").read_text())] == ["v-old", "v-new"]
    assert json.loads((repo / "mlops/baseline.json").read_text())["accuracy"] == 0.95
    assert git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "retrain/v-new"
    assert "Promote v-new" in git(repo, "log", "-1", "--format=%s")
    assert git(repo, "rev-parse", "main") != git(repo, "rev-parse", "HEAD")      # main itself is untouched


def test_failing_project_tests_restore_everything(repo):
    (repo / "tests/test_ok.py").write_text("def test_ok():\n    assert False\n")
    assert not retrain.promote(repo / "candidate.onnx", "v-new", CMP, [0.9], INFO, repo / "mlops/reports/r.md")
    assert (repo / "edge/weather_yolo26n.onnx").read_bytes() == b"old"
    assert (repo / "edge/web/public/model/weather_yolo26n.onnx").read_bytes() == b"old"
    assert '"v-old"' in (repo / "edge/web/src/lib/config.js").read_text()
    assert git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "main"
