"""Lightweight language detection: Japanese vs English.

No model needed. Japanese text is identified by the share of kana and kanji
characters among letters. Kana is decisive (Chinese has kanji but no kana),
so a single hiragana/katakana run is a strong Japanese signal.
"""
import re

_KANA = re.compile(r"[぀-ゟ゠-ヿｦ-ﾟ]")
_KANJI = re.compile(r"[一-鿿㐀-䶿]")
_LATIN = re.compile(r"[A-Za-z]")


def detect_language(text: str) -> str:
    """Return "ja" or "en"."""
    kana = len(_KANA.findall(text))
    kanji = len(_KANJI.findall(text))
    latin = len(_LATIN.findall(text))
    if kana >= 1 and (kana + kanji) >= 0.2 * max(latin, 1):
        return "ja"
    if kanji > latin:
        return "ja"
    return "en"
