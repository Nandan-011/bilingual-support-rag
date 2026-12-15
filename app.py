"""FastAPI server: JSON API plus a one-page web UI.

  uvicorn app:app --reload        then open http://localhost:8000
  POST /api/ask {"question": "...", "k": 5}
"""
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag.generate import MODEL, has_llm
from rag.index import Index
from rag.pipeline import answer

ROOT = Path(__file__).parent
INDEX_DIR = ROOT / "index"

app = FastAPI(title="Bilingual Support RAG (JA/EN)")
_index: Index | None = None


def get_index() -> Index:
    global _index
    if _index is None:
        if not (INDEX_DIR / "chunks.json").exists():
            raise HTTPException(503, "Index not built. Run: python -m scripts.ingest")
        _index = Index.load(INDEX_DIR)
    return _index


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=5, ge=1, le=10)


@app.post("/api/ask")
def ask(body: Ask):
    return answer(get_index(), body.question.strip(), k=body.k)


@app.get("/api/health")
def health():
    ix = get_index()
    return {"chunks": len(ix.chunks), "embedder": ix.kind, "llm": MODEL if has_llm() else "offline (extractive)"}


@app.get("/")
def home():
    return FileResponse(ROOT / "static/index.html")
