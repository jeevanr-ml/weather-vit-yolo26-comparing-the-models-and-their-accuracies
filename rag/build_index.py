"""Build the search index for the RAG assistant from your PDFs.

    python rag/build_index.py

Reads each PDF page by page, cleans the text, cuts it into overlapping chunks (each remembers its source
and page number), embeds them with a small local model and saves them to rag/index/.
Run it again whenever you add or change PDFs. Needs the models from download_models.py.
"""
import hashlib
import json
import os
import re
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pymupdf
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent
INDEX_DIR = HERE / "index"
EMBED_MODEL_DIR = HERE / "models" / "bge-small-en-v1.5"

LOCAL_SOURCES = HERE / "sources_local.json"   # your own list: [["label", "path to pdf"], ...], not uploaded
if LOCAL_SOURCES.is_file():
    SOURCES = [(label, Path(path)) for label, path in json.loads(LOCAL_SOURCES.read_text(encoding="utf-8"))]
else:
    SOURCES = [("Machine Learning with Python", Path.home() / "Desktop" / "Machine Learning with Python.pdf")]

MAX_CHARS = 900       # target chunk size
OVERLAP_CHARS = 150   # the end of a chunk is repeated at the start of the next, so ideas aren't cut in half
MIN_PAGE_CHARS = 150  # pages with less text (covers, blank pages, pure figures) are skipped
MAX_DIGIT_RATIO = 0.2  # chunks that are mostly numbers are tables of contents or indexes


def clean(text: str) -> str:
    text = re.sub(r"(\.\s?){4,}", " ", text)  # dot leaders in tables of contents
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # words hyphenated across lines
    return re.sub(r"\s+", " ", text).strip()


def chunk_page(text: str) -> list:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, current = [], ""
    for sentence in sentences:
        if current and len(current) + len(sentence) > MAX_CHARS:
            chunks.append(current)
            current = current[-OVERLAP_CHARS:].split(" ", 1)[-1]  # start at a word boundary
        current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def fingerprint(path: Path) -> str:
    """Hash of the first pages' text, so identical copies of a book are only indexed once."""
    with pymupdf.open(path) as doc:
        sample = "".join(doc[i].get_text() for i in range(min(25, len(doc))))
    return hashlib.sha256(sample.encode("utf-8", "ignore")).hexdigest()


def extract_chunks() -> list:
    chunks, seen = [], {}
    for label, path in SOURCES:
        if not path.is_file():
            print(f"[skip] not found: {path}")
            continue
        digest = fingerprint(path)
        if digest in seen:
            print(f"[skip] {path.name} has the same content as '{seen[digest]}'")
            continue
        seen[digest] = label
        kept = 0
        with pymupdf.open(path) as doc:
            for page_index, page in enumerate(doc):
                text = clean(page.get_text())
                if len(text) < MIN_PAGE_CHARS:
                    continue
                for piece in chunk_page(text):
                    digits = sum(c.isdigit() for c in piece) / len(piece)
                    if len(piece) >= 120 and digits <= MAX_DIGIT_RATIO:
                        chunks.append({"source": label, "page": page_index + 1, "text": piece})
                        kept += 1
            print(f"[ok] {label}: {len(doc)} pages -> {kept} chunks")
    return chunks


def main() -> None:
    if not (EMBED_MODEL_DIR / "model.safetensors").is_file():
        raise SystemExit("Embedding model missing. Run: python rag/download_models.py")
    chunks = extract_chunks()
    if not chunks:
        raise SystemExit("No text found in the PDFs.")

    print(f"Embedding {len(chunks)} chunks on the CPU...")
    start = time.time()
    model = SentenceTransformer(str(EMBED_MODEL_DIR), device="cpu")
    vectors = model.encode([c["text"] for c in chunks], batch_size=32, normalize_embeddings=True,
                           show_progress_bar=True, convert_to_numpy=True).astype(np.float32)

    INDEX_DIR.mkdir(exist_ok=True)
    np.save(INDEX_DIR / "embeddings.npy", vectors)
    (INDEX_DIR / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(chunks)} chunks ({vectors.shape[1]}-dim) to {INDEX_DIR} in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
