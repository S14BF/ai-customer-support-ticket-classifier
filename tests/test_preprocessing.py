"""Unit tests for NLP text preprocessing pipeline."""

from __future__ import annotations

from src.preprocessing.text_cleaner import SupportTextCleaner, clean_support_text


def test_clean_support_text_normalizes_whitespace_and_case() -> None:
    raw = "   My   CARD   was   CHARGED   twice!!   "
    cleaned = clean_support_text(raw)
    assert cleaned == "my card was charged twice!!"


def test_clean_support_text_preserves_negations_and_currency() -> None:
    raw = "I haven't received £50 from the ATM."
    cleaned = clean_support_text(raw)
    assert "haven't" in cleaned
    assert "gbp" in cleaned
    assert "50" in cleaned


def test_support_text_cleaner_transformer_handles_batch() -> None:
    cleaner = SupportTextCleaner()
    inputs = ["  Hello World  ", "Card $100 declined?"]
    outputs = cleaner.fit_transform(inputs)
    assert outputs == ["hello world", "card usd 100 declined?"]
