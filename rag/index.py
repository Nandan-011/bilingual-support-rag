"""Vector store + hybrid retriever.

The store is a normalised numpy matrix saved to disk. With a few hundred
chunks, exact brute-force cosine search takes well under a millisecond, so an
ANN library would add a dependency without adding speed. The interface
(build / save / load / search) is the same one you would put in front of
FAISS, pgvector or Qdrant at larger scale.

Retrieval is hybrid: dense vectors catch paraphrases and cross-language
matches, BM25 catches exact terms such as amounts, menu paths and product
names ("110円", "Hoshi Card"). The two ranked lists are merged with
Reciprocal Rank Fusion, which needs no score calibration between them.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .bm25 import BM25
from .chunk import Chunk, load_corpus
from .embed import best_available, make_embedder

RRF_K = 60
SAME_LANG_BONUS = 0.004  # small nudge so citations prefer the asker's language


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense_rank: int | None
    bm25_rank: int | None


class Index:
    def __init__(self, chunks, matrix, embedder, kind):
        self.chunks, self.matrix, self.embedder, self.kind = chunks, matrix, embedder, kind
        self.bm25 = BM25([f"{c.title} {c.section} {c.text}" for c in chunks])

    @staticmethod
    def _passage(c: Chunk) -> str:
        return f"{c.title} / {c.section}: {c.text}"

    @classmethod
    def build(cls, docs_dir: Path, kind: str = "e5") -> "Index":
        if kind == "auto":
            kind = best_available()
        chunks = load_corpus(docs_dir)
        emb = make_embedder(kind)
        passages = [cls._passage(c) for c in chunks]
        emb.fit(passages)
        return cls(chunks, emb.embed_passages(passages), emb, kind)

    def save(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "vectors.npy", self.matrix)
        (out / "chunks.json").write_text(
            json.dumps({"embedder": self.kind, "chunks": [c.to_dict() for c in self.chunks]}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        self.embedder.save(out / "embedder.bin")

    @classmethod
    def load(cls, out: Path) -> "Index":
        meta = json.loads((out / "chunks.json").read_text(encoding="utf-8"))
        emb = make_embedder(meta["embedder"]).load(out / "embedder.bin")
        chunks = [Chunk(**c) for c in meta["chunks"]]
        return cls(chunks, np.load(out / "vectors.npy"), emb, meta["embedder"])

    def search(self, query: str, k: int = 5, lang: str | None = None, mode: str = "hybrid") -> list[Hit]:
        n = len(self.chunks)
        dense = self.matrix @ self.embedder.embed_query(query)
        dense_order = list(np.argsort(-dense))
        bm = np.array(self.bm25.scores(query))
        bm_order = [i for i in np.argsort(-bm) if bm[i] > 0]
        d_rank = {int(i): r for r, i in enumerate(dense_order)}
        b_rank = {int(i): r for r, i in enumerate(bm_order)}

        scores = np.zeros(n)
        for i in range(n):
            if mode in ("hybrid", "dense"):
                scores[i] += 1 / (RRF_K + d_rank[i] + 1)
            if mode in ("hybrid", "bm25") and i in b_rank:
                scores[i] += 1 / (RRF_K + b_rank[i] + 1)
            if lang and self.chunks[i].lang == lang:
                scores[i] += SAME_LANG_BONUS
        top = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i]), d_rank.get(int(i)), b_rank.get(int(i))) for i in top]
