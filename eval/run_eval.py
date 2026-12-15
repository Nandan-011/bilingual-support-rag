"""Retrieval eval: python -m eval.run_eval [--embedder e5|char]

Each question has a gold topic (a doc, in either language). We report, per
retrieval mode, Hit@1, Hit@3 and MRR@5 on topic, plus how often the top hit is
in the asker's own language.
"""
import argparse
import json
from pathlib import Path

from rag.index import Index
from rag.lang import detect_language

ROOT = Path(__file__).resolve().parent.parent


def evaluate(ix: Index, qs: list[dict], mode: str) -> dict:
    h1 = h3 = rr = same = 0.0
    misses = []
    for item in qs:
        lang = detect_language(item["q"])
        hits = ix.search(item["q"], k=5, lang=lang, mode=mode)
        topics = [h.chunk.doc_id.split("/")[1] for h in hits]
        rank = topics.index(item["topic"]) + 1 if item["topic"] in topics else None
        h1 += rank == 1
        h3 += bool(rank and rank <= 3)
        rr += 1 / rank if rank else 0
        same += hits[0].chunk.lang == lang
        if rank != 1:
            misses.append((item["q"], item["topic"], topics[:3]))
    n = len(qs)
    return {"hit@1": h1 / n, "hit@3": h3 / n, "mrr@5": rr / n, "same_lang@1": same / n, "misses": misses}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default=None, help="build a fresh index with this embedder instead of loading ./index")
    ap.add_argument("--show-misses", action="store_true")
    a = ap.parse_args()
    ix = Index.build(ROOT / "data/docs", a.embedder) if a.embedder else Index.load(ROOT / "index")
    qs = [json.loads(l) for l in (ROOT / "eval/questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"embedder={ix.kind}  questions={len(qs)}")
    print(f"{'mode':8} {'hit@1':>6} {'hit@3':>6} {'mrr@5':>6} {'sameLang@1':>11}")
    for mode in ("bm25", "dense", "hybrid"):
        r = evaluate(ix, qs, mode)
        print(f"{mode:8} {r['hit@1']:6.2f} {r['hit@3']:6.2f} {r['mrr@5']:6.2f} {r['same_lang@1']:11.2f}")
        if a.show_misses:
            for m in r["misses"]:
                print("   miss:", m)
