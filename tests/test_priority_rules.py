"""Unit tests for transparent rule-based priority assignment."""

from __future__ import annotations

from src.prediction.priority_rules import PRIORITY_SOURCE_LABEL, evaluate_priority


def test_high_priority_on_stolen_card_intent() -> None:
    decision = evaluate_priority("lost_or_stolen_card", "I lost my card today")
    assert decision.priority == "HIGH"
    assert decision.priority_source == PRIORITY_SOURCE_LABEL
    assert "freeze" in decision.recommended_next_action.lower()


def test_high_priority_escalated_by_urgent_keyword() -> None:
    decision = evaluate_priority("card_arrival", "Urgent! There is fraud on my account.")
    assert decision.priority == "HIGH"
    assert any("fraud" in reason.lower() for reason in decision.reasons)


def test_medium_priority_on_declined_payment() -> None:
    decision = evaluate_priority("declined_card_payment", "My card payment was declined at checkout.")
    assert decision.priority == "MEDIUM"


def test_low_priority_on_general_info() -> None:
    decision = evaluate_priority("exchange_rate", "What exchange rate do you use?")
    assert decision.priority == "LOW"


def test_low_confidence_adds_review_reason() -> None:
    decision = evaluate_priority("exchange_rate", "Check something please", low_confidence=True)
    assert any("human triage" in r.lower() for r in decision.reasons)
