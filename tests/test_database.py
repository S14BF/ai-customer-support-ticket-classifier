"""Tests for SQLAlchemy database operations and failure handling."""

from __future__ import annotations

from unittest.mock import MagicMock
import pytest
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.database.repository import (
    DatabaseOperationError,
    create_feedback,
    create_ticket_with_predictions,
    get_analytics_summary,
    get_ticket_by_id,
    list_tickets,
)


def _sample_prediction_payload() -> dict:
    return {
        "customer_message": "My card was swallowed by the ATM.",
        "predicted_intent": "card_swallowed",
        "confidence": 0.91,
        "priority": "HIGH",
        "priority_source": "Rule-based priority recommendation (not an ML prediction)",
        "low_confidence": False,
        "explanation": ["Matched ATM and swallowed card terms."],
        "recommended_next_action": "Deactivate swallowed card immediately.",
        "top_predictions": [
            {"intent": "card_swallowed", "confidence": 0.91},
            {"intent": "atm_support", "confidence": 0.05},
            {"intent": "lost_or_stolen_card", "confidence": 0.02},
        ],
    }


def test_create_list_get_ticket_and_feedback(db_session: Session) -> None:
    ticket = create_ticket_with_predictions(db_session, _sample_prediction_payload())
    assert ticket.id is not None
    assert len(ticket.predictions) == 3

    fetched = get_ticket_by_id(db_session, ticket.id)
    assert fetched is not None
    assert fetched.predicted_intent == "card_swallowed"

    filtered = list_tickets(db_session, priority="HIGH", search="swallowed")
    assert len(filtered) == 1

    fb = create_feedback(db_session, ticket.id, "card_swallowed", "Verified by agent")
    assert fb is not None
    assert fb.actual_intent == "card_swallowed"

    analytics = get_analytics_summary(db_session)
    assert analytics["total_tickets"] == 1
    assert analytics["priority_counts"]["HIGH"] == 1
    assert analytics["feedback_count"] == 1


def test_database_failure_raises_safe_error() -> None:
    broken_db = MagicMock(spec=Session)
    broken_db.commit.side_effect = SQLAlchemyError("disk I/O error")

    with pytest.raises(DatabaseOperationError):
        create_ticket_with_predictions(broken_db, _sample_prediction_payload())
    broken_db.rollback.assert_called_once()
