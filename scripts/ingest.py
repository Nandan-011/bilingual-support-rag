"""Build the index: python -m scripts.ingest [--embedder auto|e5|char]

auto (the default) uses e5 when sentence-transformers is installed, else char.
"""
import argparse
import time
from pathlib import Path

from rag.index import Index

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="auto", choices=["auto", "e5", "char"])
    ap.add_argument("--docs", default=str(ROOT / "data/docs"))
    ap.add_argument("--out", default=str(ROOT / "index"))
    a = ap.parse_args()
    t = time.perf_counter()
    ix = Index.build(Path(a.docs), a.embedder)
    ix.save(Path(a.out))
    langs = {l: sum(c.lang == l for c in ix.chunks) for l in ("ja", "en")}
    print(f"Indexed {len(ix.chunks)} chunks {langs} with {ix.kind} in {time.perf_counter() - t:.1f}s -> {a.out}")
