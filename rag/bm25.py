"""Small BM25 over character bigrams.

Japanese has no spaces, so word-level BM25 would need a morphological analyzer
(MeCab / SudachiPy). Character bigrams are the classic tokenizer-free
alternative and work well for short support docs. English uses lowercase words.
"""
from __future__ import annotations

import math
import re
from collections import Counter

_WORD = re.compile(r"[a-z0-9]+")
_CJK = re.compile(r"[぀-ヿ㐀-鿿ｦ-ﾟ0-9０-９]+")


def tokenize(text: str) -> list[str]:
    text = text.lower()
    toks = _WORD.findall(text)
    for run in _CJK.findall(text):
        toks.extend(run[i:i + 2] for i in range(max(len(run) - 1, 1)))
    return toks


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = sum(self.lens) / max(len(self.lens), 1)
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, ln in zip(self.tfs, self.lens):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / self.avg))
            out.append(s)
        return out
