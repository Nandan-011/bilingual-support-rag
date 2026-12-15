from __future__ import annotations

import time

from .generate import generate_answer
from .index import Index
from .lang import detect_language


def answer(index: Index, question: str, k: int = 5) -> dict:
    t0 = time.perf_counter()
    lang = detect_language(question)
    hits = index.search(question, k=k, lang=lang)
    t1 = time.perf_counter()
    gen = generate_answer(question, hits, lang)
    t2 = time.perf_counter()
    return {
        "question": question,
        "language": lang,
        "answer": gen["answer"],
        "mode": gen["mode"],
        "sources": [
            {
                "n": n,
                "id": h.chunk.id,
                "lang": h.chunk.lang,
                "title": h.chunk.title,
                "section": h.chunk.section,
                "text": h.chunk.text,
                "score": round(h.score, 4),
                "cited": n in gen["cited"],
            }
            for n, h in enumerate(hits, 1)
        ],
        "timing_ms": {"retrieve": round((t1 - t0) * 1000, 1), "generate": round((t2 - t1) * 1000, 1)},
    }
