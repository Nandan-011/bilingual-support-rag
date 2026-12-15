"""Markdown-aware, language-aware chunking.

Docs are split by "## " sections first (so a chunk never mixes topics), then
by sentence. Japanese sentences end with 。！？ and have no spaces, so a
whitespace tokenizer would fail. Chunk size is measured in characters, with a
smaller budget for Japanese because one Japanese character carries roughly as
much meaning as 2-3 English characters.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path

from .lang import detect_language

MAX_CHARS = {"ja": 220, "en": 600}
_SENT_JA = re.compile(r"(?<=[。！？])")
_SENT_EN = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    id: str
    doc_id: str
    lang: str
    title: str
    section: str
    text: str

    def to_dict(self):
        return asdict(self)


def split_sentences(text: str, lang: str) -> list[str]:
    parts = (_SENT_JA if lang == "ja" else _SENT_EN).split(text)
    return [p.strip() for p in parts if p.strip()]


def _pack(sentences: list[str], limit: int, sep: str) -> list[str]:
    """Greedy-pack sentences into chunks, overlapping one sentence."""
    chunks, cur = [], []
    for s in sentences:
        if cur and sum(len(x) for x in cur) + len(s) > limit:
            chunks.append(cur)
            cur = [cur[-1]]  # one-sentence overlap keeps context across the cut
        cur.append(s)
    if cur and (not chunks or cur != chunks[-1][-1:]):
        chunks.append(cur)
    return [sep.join(c) for c in chunks]


def chunk_markdown(path: Path, lang: str | None = None) -> list[Chunk]:
    raw = path.read_text(encoding="utf-8")
    lang = lang or detect_language(raw)
    title, sections, cur_name, cur_lines = path.stem, [], None, []
    for line in raw.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            if cur_lines:
                sections.append((cur_name, " ".join(cur_lines)))
            cur_name, cur_lines = line[3:].strip(), []
        elif line.strip():
            cur_lines.append(line.strip())
    if cur_lines:
        sections.append((cur_name, " ".join(cur_lines)))

    doc_id = f"{lang}/{path.stem}"
    out = []
    for si, (name, body) in enumerate(sections):
        sents = split_sentences(body, lang)
        packed = _pack(sents, MAX_CHARS[lang], "" if lang == "ja" else " ")
        for ci, piece in enumerate(packed):
            out.append(Chunk(f"{doc_id}#{si}.{ci}", doc_id, lang, title, name or title, piece))
    return out


def load_corpus(root: Path) -> list[Chunk]:
    chunks = []
    for path in sorted(root.glob("*/*.md")):
        chunks.extend(chunk_markdown(path, lang=path.parent.name))
    return chunks
