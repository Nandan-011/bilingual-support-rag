"""Embedding backends.

- E5Embedder: intfloat/multilingual-e5-small via sentence-transformers. One
  vector space for Japanese and English, so an English question can retrieve a
  Japanese passage and vice versa. Downloads ~470 MB on first run, CPU is fine.
- CharNgramEmbedder: TF-IDF over character 2-4 grams. Needs no download and no
  Japanese tokenizer (character n-grams sidestep word segmentation), so the app
  runs fully offline. It does not match across languages.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np


def _normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.clip(n, 1e-12, None)


class CharNgramEmbedder:
    name = "char-ngram-tfidf"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, lowercase=True)

    def fit(self, texts: list[str]):
        self.vec.fit(texts)
        return self

    def embed_passages(self, texts):
        return _normalize(self.vec.transform(texts).toarray().astype(np.float32))

    def embed_query(self, text):
        return self.embed_passages([text])[0]

    def save(self, path: Path):
        path.write_bytes(pickle.dumps(self.vec))

    def load(self, path: Path):
        self.vec = pickle.loads(path.read_bytes())
        return self


class E5Embedder:
    name = "multilingual-e5-small"
    model_id = "intfloat/multilingual-e5-small"

    def __init__(self):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(self.model_id)

    def fit(self, texts):
        return self

    # E5 expects these prefixes; skipping them noticeably hurts retrieval.
    def embed_passages(self, texts):
        return self.model.encode([f"passage: {t}" for t in texts], normalize_embeddings=True).astype(np.float32)

    def embed_query(self, text):
        return self.model.encode([f"query: {text}"], normalize_embeddings=True)[0].astype(np.float32)

    def save(self, path: Path):
        path.write_text(self.model_id)

    def load(self, path: Path):
        return self


def best_available() -> str:
    """'e5' if sentence-transformers is installed, else the offline 'char' embedder."""
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        return "char"
    return "e5"


def make_embedder(kind: str):
    if kind == "auto":
        kind = best_available()
    if kind == "e5":
        return E5Embedder()
    if kind == "char":
        return CharNgramEmbedder()
    raise ValueError(f"unknown embedder {kind!r} (use 'e5' or 'char')")
