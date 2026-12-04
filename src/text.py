"""Text normalisation helpers shared by indexing and evaluation."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Iterable

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_PAREN_RE = re.compile(r"\s*\([^)]*\)")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "into", "is", "it", "of", "on", "or", "that", "the", "their", "this",
    "to", "using", "via", "what", "when", "where", "which", "with",
}


def clean(value: object) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    return re.sub(r"\s+", " ", text).strip()


def norm_label(value: object) -> str:
    text = clean(value).lower()
    text = _PAREN_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def singular(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokens(value: object) -> list[str]:
    return [
        singular(t)
        for t in _TOKEN_RE.findall(norm_label(value))
        if t not in STOPWORDS
    ]


def token_set(value: object) -> set[str]:
    return set(tokens(value))


def token_coverage(query: str, document: str) -> float:
    query_tokens = token_set(query)
    if not query_tokens:
        return 0.0
    return len(query_tokens & token_set(document)) / len(query_tokens)


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    left, right = set(a), set(b)
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def top_terms(values: Iterable[str], limit: int = 10) -> list[str]:
    return [term for term, _ in Counter(values).most_common(limit)]
