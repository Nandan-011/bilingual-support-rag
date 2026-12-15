from pathlib import Path

from rag.bm25 import tokenize
from rag.chunk import load_corpus, split_sentences
from rag.generate import cited_numbers
from rag.index import Index
from rag.lang import detect_language

DOCS = Path(__file__).resolve().parent.parent / "data/docs"


def test_detect_language():
    assert detect_language("ポイントの有効期限は？") == "ja"
    assert detect_language("How long do points last?") == "en"
    assert detect_language("Hoshi Payのチャージ方法") == "ja"
    assert detect_language("What does 凍結 mean?") == "en"


def test_japanese_sentence_split():
    assert split_sentences("今日は晴れです。明日は雨？はい！", "ja") == ["今日は晴れです。", "明日は雨？", "はい！"]


def test_bigram_tokenizer_handles_no_spaces():
    assert tokenize("手数料") == ["手数", "数料"]


def test_corpus_is_bilingual_and_aligned():
    chunks = load_corpus(DOCS)
    ja = {c.doc_id.split("/")[1] for c in chunks if c.lang == "ja"}
    en = {c.doc_id.split("/")[1] for c in chunks if c.lang == "en"}
    assert ja == en and len(ja) == 6


def test_citation_parsing_ignores_out_of_range():
    assert cited_numbers("Fee is 110 yen [2][9] and free [1].", k=5) == [1, 2]


def test_offline_retrieval_finds_fee_passage():
    ix = Index.build(DOCS, "char")
    hit = ix.search("コンビニATMの手数料", k=1, lang="ja")[0]
    assert "110円" in hit.chunk.text
