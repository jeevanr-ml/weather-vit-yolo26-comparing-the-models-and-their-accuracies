"""Download the two search models used by the RAG assistant into rag/models/ (needs internet, once).

    python rag/download_models.py

Safe to re-run: finished files are kept and interrupted downloads resume. After this, everything works offline.
"""
import time
from pathlib import Path

from huggingface_hub import snapshot_download

MODELS_DIR = Path(__file__).resolve().parent / "models"

MODELS = {
    # name on disk: (Hugging Face repo, only the file types we need)
    "bge-small-en-v1.5": ("BAAI/bge-small-en-v1.5",
                          ["*.json", "*.txt", "model.safetensors", "1_Pooling/*"]),
    "ms-marco-minilm-l12": ("cross-encoder/ms-marco-MiniLM-L12-v2",
                            ["*.json", "*.txt", "model.safetensors"]),
}


def download(name: str, repo: str, patterns: list, attempts: int = 12) -> None:
    target = MODELS_DIR / name
    for attempt in range(1, attempts + 1):
        try:
            # one file at a time: parallel downloads were being reset by this network
            snapshot_download(repo, local_dir=target, allow_patterns=patterns, max_workers=1)
            print(f"[ok] {name} -> {target}", flush=True)
            return
        except Exception as exc:
            wait = min(30, 3 * attempt)
            print(f"[retry {attempt}/{attempts}] {name}: {type(exc).__name__}; waiting {wait}s", flush=True)
            time.sleep(wait)
    raise SystemExit(f"Could not download {name} after {attempts} attempts.")


if __name__ == "__main__":
    for model_name, (repo_id, file_patterns) in MODELS.items():
        download(model_name, repo_id, file_patterns)
    print("All models downloaded.")
