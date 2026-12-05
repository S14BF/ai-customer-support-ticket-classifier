"""NLP text preprocessing utilities and Scikit-learn compatible transformer."""

from __future__ import annotations

import re
from typing import Iterable, List

from sklearn.base import BaseEstimator, TransformerMixin

_WHITESPACE_RE = re.compile(r"\s+")
# Keep letters, numbers, apostrophes, and core banking symbols (?, !, %, $, £, €)
_PUNCT_NOISE_RE = re.compile(r"[^\w\s'?!%$£€-]")
_DASH_EDGE_RE = re.compile(r"(?<!\w)-|-(?!\w)")


def clean_support_text(text: str) -> str:
    """Gently normalize customer support text while preserving intent signals.

    We intentionally keep negations ("not", "haven't", "can't"), numbers, and
    domain punctuation cues rather than aggressively stripping stopwords or
    stemming, because short banking queries rely on subtle phrasing differences
    (e.g., "cash withdrawal not received" vs "cash withdrawal charge").
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    normalized = text.lower().strip()
    # Replace currency symbols with spaced tokens so TF-IDF captures them cleanly
    normalized = normalized.replace("£", " gbp ").replace("€", " eur ").replace("$", " usd ")
    normalized = _PUNCT_NOISE_RE.sub(" ", normalized)
    normalized = _DASH_EDGE_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


class SupportTextCleaner(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer applying `clean_support_text` inside a Pipeline."""

    def fit(self, X: Iterable[str], y=None):  # noqa: N803, ANN001
        return self

    def transform(self, X: Iterable[str]) -> List[str]:  # noqa: N803
        return [clean_support_text(item) for item in X]
