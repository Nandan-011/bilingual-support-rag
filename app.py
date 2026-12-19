import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag.generate import MODEL, has_llm
from rag.index import Index
from rag.pipeline import answer

ROOT = Path(__file__).parent
INDEX_DIR = Path(os.environ.get("INDEX_DIR") or ("/tmp/index" if os.environ.get("VERCEL") else ROOT / "index"))
DOCS_DIR = ROOT / "data/docs"
log = logging.getLogger("uvicorn.error")

_index: Index | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_index()
    yield


app = FastAPI(title="Bilingual Support RAG (JA/EN)", lifespan=lifespan)


def get_index() -> Index:
    global _index
    if _index is None:
        if (INDEX_DIR / "chunks.json").exists():
            _index = Index.load(INDEX_DIR)
        else:
            log.info("No index found in %s, building it now...", INDEX_DIR)
            try:
                _index = Index.build(DOCS_DIR, "auto")
                _index.save(INDEX_DIR)
            except Exception as e:
                log.warning("Index build failed (%s), retrying with the offline char embedder", e)
                _index = Index.build(DOCS_DIR, "char")
                _index.save(INDEX_DIR)
            log.info("Index ready: %d chunks, embedder=%s", len(_index.chunks), _index.kind)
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
