# Bilingual Support RAG (日本語 / English)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white&style=flat-square) ![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white&style=flat-square) ![Claude API](https://img.shields.io/badge/Claude%20API-claude--opus--5--5-B85C38?style=flat-square) ![Retrieval](https://img.shields.io/badge/retrieval-hybrid%20dense%20%2B%20BM25-4B5563?style=flat-square) ![License](https://img.shields.io/badge/license-MIT-555?style=flat-square)

A retrieval-augmented help-center assistant that answers customer questions in **Japanese or English** from a bilingual knowledge base, with **numbered citations** back to the source articles.

Ask 「コンビニATMでチャージすると手数料はかかりますか？」 and you get a polite Japanese answer citing the fee article. Ask the same thing in English and the answer comes back in English. The language of the answer follows the user, not the documents.

The demo company, **Hoshi Pay** (a mobile wallet), is fictional. Its 12 help articles (6 topics × 2 languages) were written for this project and live in `data/docs/`.

![Demo: a Japanese and an English question, each answered in its own language with numbered sources](docs/demo.gif)

| 日本語 | English |
|---|---|
| ![Japanese question answered with a citation](docs/screenshot.png) | ![English question answered with a citation](docs/screenshot-en.png) |

## Why this project

Japanese companies building AI support tools face problems that English-only RAG tutorials skip:

| Problem | What this repo does |
|---|---|
| Japanese has no spaces, so word tokenizers break | Sentence splitting on 。！？, character-bigram BM25, character n-gram TF-IDF. No MeCab needed. |
| Japanese packs more meaning per character | Language-specific chunk budgets (220 chars JA, 600 EN), split by section first so chunks never mix topics |
| Users ask in one language, docs exist in another | Multilingual embeddings (`multilingual-e5-small`) put both languages in one vector space |
| Exact terms matter in support (amounts, menu paths, product names) | Hybrid retrieval: dense + BM25 merged with Reciprocal Rank Fusion |
| Answers must be checkable | Every claim cites a numbered source; the UI highlights cited passages |
| The answer must match the user's language and politeness | Kana/kanji-ratio language detection; Japanese answers in です・ます調 |

## Architecture

```
 data/docs/{ja,en}/*.md
        │  chunk.py   section → sentence → packed chunks (language-aware sizes, 1-sentence overlap)
        ▼
 embed.py ──► index.py  numpy vector store (+ BM25 over char bigrams)       ← scripts/ingest.py
                 │
 question ─► lang.py (ja/en) ─► hybrid search (dense ⊕ BM25, RRF, same-language nudge) ─► top-k chunks
                                                                                          │
                                         generate.py: Claude, answer only from [1]..[k], cite, reply in user's language
                                                                                          │
                                              FastAPI  /api/ask  ──►  static/index.html (answer + sources)
```

**Stack choices**

- **Python + FastAPI**: the RAG logic stays in plain Python modules; the API is a thin layer, so the same `/api/ask` endpoint can back a web page, a Slack or LINE bot, or a widget.
- **Claude (`claude-opus-5-5`, effort `low`)** for generation: strong Japanese and reliable at following "answer only from sources and cite". Set `CLAUDE_MODEL` to use a different model. Server-side refusal fallback is on.
- **numpy vector store**: with a few hundred chunks, exact cosine search is sub-millisecond. `Index` has a build/save/load/search interface that maps onto FAISS, pgvector or Qdrant when the corpus grows.
- **Two embedders**: `e5` (multilingual-e5-small, cross-lingual, ~470 MB download) and `char` (TF-IDF over character n-grams, zero download, same-language only). The app and the tests run fully offline with `char`.
- **No LLM key? Still works.** Without `ANTHROPIC_API_KEY` the app returns the best matching passage (extractive mode), so the retrieval side can be demoed anywhere.

## Run it

macOS / Linux:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                        # add requirements-e5.txt for the multilingual e5 embedder
python -m scripts.ingest                               # optional: the server builds the index on first start
cp .env.example .env                                   # then paste your key into .env (optional)
uvicorn app:app --reload                               # open http://localhost:8000
```

Windows (PowerShell):

```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt                        # add requirements-e5.txt for the multilingual e5 embedder
python -m scripts.ingest                               # optional: the server builds the index on first start
Copy-Item .env.example .env                            # then paste your key into .env (optional)
uvicorn app:app --reload                               # open http://localhost:8000
```

`scripts.ingest` picks the embedder automatically: `e5` when `sentence-transformers` is installed (`requirements-e5.txt`), otherwise the offline `char` embedder. Force one with `--embedder e5` or `--embedder char`. If `./index` is missing when the server starts, it builds it itself. After switching embedders, delete `index/` or re-run the ingest.

The key is read from `.env` (or from an exported `ANTHROPIC_API_KEY`); `.env` is git-ignored, so the key never gets committed. If the Claude API call fails (wrong key, no credit, no network), the app falls back to the extractive answer and says so in the `mode` field instead of returning an error.

API:

```bash
curl -X POST localhost:8000/api/ask -H 'Content-Type: application/json' \
     -d '{"question": "ポイントの有効期限は？"}'
```

Returns the answer, detected language, the retrieved sources with scores and which ones were cited, and retrieval and generation timings.

## Evaluation

`eval/questions.jsonl` holds 24 questions (12 Japanese, 12 English), each labelled with the topic that answers it. `python -m eval.run_eval` reports Hit@1, Hit@3, MRR@5 and how often the top hit is in the asker's language, for BM25, dense, and hybrid retrieval.

Offline embedder (`--embedder char`):

| mode | Hit@1 | Hit@3 | MRR@5 | same language @1 |
|---|---|---|---|---|
| BM25 (char bigrams) | 0.75 | 0.96 | 0.85 | 1.00 |
| dense (char n-gram TF-IDF) | 0.92 | 1.00 | 0.96 | 1.00 |
| hybrid (RRF) | 0.88 | 1.00 | 0.93 | 1.00 |

Both offline retrievers are lexical, so fusing them adds little here. Run `python -m eval.run_eval --embedder e5` to measure the multilingual model; that is where hybrid retrieval should help most, because BM25 then adds exact-term matching to a semantic retriever.

```bash
pytest -q        # language detection, Japanese sentence splitting, tokenizer, citations, retrieval
```

## Project layout

```
rag/lang.py       language detection (kana / kanji ratio)
rag/chunk.py      markdown + sentence-aware chunking
rag/embed.py      multilingual-e5 and char n-gram embedders
rag/bm25.py       BM25 over character bigrams
rag/index.py      vector store + hybrid retriever (RRF)
rag/generate.py   Claude prompt, citations, offline fallback
rag/pipeline.py   question → language → retrieve → answer
app.py            FastAPI server
static/           single-page UI
eval/             labelled questions + retrieval metrics
```

## Next steps

- Swap the numpy store for pgvector and add incremental ingestion
- Add a reranker (e.g. a multilingual cross-encoder) after hybrid retrieval
- Grade answers too, not only retrieval: faithfulness to cited sources, answer language, politeness level
- Stream answers token by token in the UI
- Plug `/api/ask` into a LINE or Slack bot

## License

MIT
