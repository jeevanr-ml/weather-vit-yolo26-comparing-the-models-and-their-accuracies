"""Find the exact passage in your PDFs that answers a question. No text is generated: you get the book's own words.

    python rag/engine.py "What is histogram equalization?"

How it works (all offline, on the CPU):
  1. Hybrid search (meaning + exact words) shortlists about 30 candidate passages.
  2. A reranker reads the question together with each candidate and scores how well it answers it.
  3. The best passage is returned, and the same reranker marks the exact sentence(s) inside it that answer the question.
Build the index first with build_index.py.
"""
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parent
INDEX_DIR = HERE / "index"
EMBED_MODEL_DIR = HERE / "models" / "bge-small-en-v1.5"
RERANK_MODEL_DIR = HERE / "models" / "ms-marco-minilm-l12"

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # recommended by the BGE authors
RRF_K = 60  # reciprocal-rank-fusion constant
CANDIDATES = 30  # how many passages the reranker reads
HIGHLIGHT_MARGIN = 2.0  # a sentence is highlighted if it scores within this of the best sentence
MAX_HIGHLIGHTS = 3
NO_MATCH_SCORE = -4.0  # reranker scores below this mean "nothing in the documents answers this"


class Retriever:
    """Stage 1: hybrid search, embedding similarity (meaning) fused with TF-IDF (exact words)."""

    def __init__(self):
        if not (INDEX_DIR / "chunks.json").is_file():
            raise FileNotFoundError("No index found. Run: python rag/build_index.py")
        from sentence_transformers import SentenceTransformer
        self.chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
        self.vectors = np.load(INDEX_DIR / "embeddings.npy")
        self.embedder = SentenceTransformer(str(EMBED_MODEL_DIR), device="cpu")
        self.tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2), min_df=1)
        self.tfidf_matrix = self.tfidf.fit_transform([c["text"] for c in self.chunks])

    def search(self, query: str, k: int = CANDIDATES) -> list:
        query_vec = self.embedder.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
        dense = self.vectors @ query_vec
        sparse = (self.tfidf_matrix @ self.tfidf.transform([query]).T).toarray().ravel()

        fused = np.zeros(len(self.chunks))
        for scores in (dense, sparse):
            order = np.argsort(-scores)[:50]
            for rank, index in enumerate(order):
                if scores[index] > 0:
                    fused[index] += 1.0 / (RRF_K + rank + 1)
        return [dict(self.chunks[i]) for i in np.argsort(-fused)[:k]]


class PassageFinder(Retriever):
    """Stages 2 and 3: pick the best passage and mark the exact sentences that answer the question."""

    def __init__(self):
        super().__init__()
        if not (RERANK_MODEL_DIR / "model.safetensors").is_file():
            raise FileNotFoundError("Reranker missing: expected it in " + str(RERANK_MODEL_DIR))
        from sentence_transformers import CrossEncoder
        self.reranker = CrossEncoder(str(RERANK_MODEL_DIR), device="cpu", max_length=384)

    def find(self, question: str, n: int = 1) -> list:
        """Return the n best passages. Each has source, page, text, score, and sentences marked highlight=True/False."""
        candidates = self.search(question, CANDIDATES)
        scores = self.reranker.predict([(question, c["text"]) for c in candidates])
        ranked = sorted(zip(scores, candidates), key=lambda pair: -pair[0])[:n]
        return [{**passage, "score": round(float(score), 2), "match": bool(score >= NO_MATCH_SCORE),
                 "sentences": self.mark_sentences(question, passage["text"])} for score, passage in ranked]

    def mark_sentences(self, question: str, text: str) -> list:
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        if len(sentences) <= 1:
            return [{"text": text, "highlight": True}]
        scores = self.reranker.predict([(question, s) for s in sentences])
        best = float(np.max(scores))
        keep = {i for i in np.argsort(-scores)[:MAX_HIGHLIGHTS] if scores[i] >= best - HIGHLIGHT_MARGIN}
        return [{"text": s, "highlight": i in keep} for i, s in enumerate(sentences)]


def show(result: dict) -> None:
    print(f"\n{result['source']}, page {result['page']}  (score {result['score']}"
          + ("" if result["match"] else ", weak match: probably not in your documents") + ")")
    print("  " + " ".join(f"**{s['text']}**" if s["highlight"] else s["text"] for s in result["sentences"]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for passage in PassageFinder().find(" ".join(sys.argv[1:])):
        show(passage)
