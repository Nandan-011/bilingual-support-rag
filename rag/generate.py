"""Answer generation with Claude, grounded in retrieved chunks.

Each retrieved chunk is numbered [1]..[k] in the prompt and Claude is asked to
cite those numbers. The answer language follows the detected question
language, whatever language the sources are in. If no API key is configured,
an extractive fallback returns the best-matching passage so the demo still
works offline.
"""
from __future__ import annotations

import os
import re

from .index import Hit

MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("CLAUDE_EFFORT", "low")  # support Q&A rarely needs deep reasoning

SYSTEM = """You are a customer-support assistant for Hoshi Pay, a Japanese mobile wallet.
Answer ONLY from the numbered sources provided. Cite every fact with its source number in square brackets, like [2].
If the sources do not contain the answer, say so plainly and suggest contacting support; never guess amounts, limits or dates.
Keep answers short: two to five sentences, or a short list.
{lang_rule}"""

LANG_RULE = {
    "ja": "Write the answer in natural, polite Japanese (です・ます調), even if a source is in English.",
    "en": "Write the answer in English, even if a source is in Japanese.",
}
NO_ANSWER = {
    "ja": "申し訳ありません。ご質問に該当する情報がヘルプ記事に見つかりませんでした。サポートまでお問い合わせください。",
    "en": "Sorry, I couldn't find this in the help articles. Please contact support.",
}


def build_context(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{n}] ({h.chunk.lang}) {h.chunk.title} > {h.chunk.section}\n{h.chunk.text}" for n, h in enumerate(hits, 1)
    )


def cited_numbers(answer: str, k: int) -> list[int]:
    nums = {int(x) for x in re.findall(r"\[(\d+)\]", answer)}
    return sorted(n for n in nums if 1 <= n <= k)


def has_llm() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def generate_answer(question: str, hits: list[Hit], lang: str) -> dict:
    if not hits:
        return {"answer": NO_ANSWER[lang], "cited": [], "mode": "none"}
    if not has_llm():
        return extractive_answer(hits, lang)

    import anthropic

    client = anthropic.Anthropic()
    user = f"Sources:\n{build_context(hits)}\n\nQuestion: {question}"
    try:
        resp = _call_claude(client, user, lang)
    except anthropic.APIError as e:
        # Bad key, no credit, network down: still answer from retrieval instead of a 500.
        out = extractive_answer(hits, lang)
        out["mode"] = f"extractive (Claude API error: {type(e).__name__})"
        return out
    if resp.stop_reason == "refusal":
        return {"answer": NO_ANSWER[lang], "cited": [], "mode": "refused"}
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    return {"answer": text, "cited": cited_numbers(text, len(hits)), "mode": f"llm:{resp.model}"}


def _call_claude(client, user: str, lang: str):
    return client.beta.messages.create(
        model=MODEL,
        max_tokens=2000,
        system=SYSTEM.format(lang_rule=LANG_RULE[lang]),
        messages=[{"role": "user", "content": user}],
        output_config={"effort": EFFORT},
        # If a safety classifier declines, the API retries on a fallback model.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )


def extractive_answer(hits: list[Hit], lang: str) -> dict:
    """Offline fallback: return the top passage in the asker's language."""
    best = next((n for n, h in enumerate(hits, 1) if h.chunk.lang == lang), 1)
    lead = "（オフラインモード：該当箇所の抜粋）" if lang == "ja" else "(Offline mode: closest passage)"
    return {"answer": f"{lead}\n{hits[best - 1].chunk.text} [{best}]", "cited": [best], "mode": "extractive"}
