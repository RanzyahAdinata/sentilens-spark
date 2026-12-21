"""Shared Indonesian E-Commerce NLP text cleaner and 6-aspect behavior detector.

Used identically in batch training and in the Live Real-Time Streamlit Analyzer.
"""

from __future__ import annotations

import re

from src.config import ASPECT_KEYWORDS, SLANG_MAP

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]+")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
_MULTI_SPACE_RE = re.compile(r"\s+")


def clean_indonesian_text(text: str) -> str:
    """Lowercase, strip URLs/punctuation/emojis, collapse repeated chars, normalize Indonesian slang."""
    if not text or not isinstance(text, str):
        return ""
    s = text.lower()
    s = _URL_RE.sub(" ", s)
    s = _NON_ALPHA_RE.sub(" ", s)
    s = _REPEAT_CHAR_RE.sub(r"\1", s)
    tokens = [SLANG_MAP.get(tok, tok) for tok in s.split()]
    return _MULTI_SPACE_RE.sub(" ", " ".join(tokens)).strip()


def detect_aspects(cleaned_text: str) -> list[str]:
    """Return list of real Indonesian e-commerce customer aspects mentioned in the review."""
    if not cleaned_text:
        return ["Umum / Lainnya"]
    padded = f" {cleaned_text} "
    matched = []
    for aspect, keywords in ASPECT_KEYWORDS.items():
        if any(f" {kw} " in padded or (len(kw) >= 5 and kw in cleaned_text) for kw in keywords):
            matched.append(aspect)
    return matched if matched else ["Umum / Lainnya"]
