"""Shared FastAPI dependencies for prediction service access and model serialization."""

from __future__ import annotations

import json
from typing import List

from fastapi import HTTPException, Request, status

from src.data.loader import format_intent_label
from src.database.models import Ticket
from src.prediction.predictor import TicketPredictionService


def get_prediction_service(request: Request) -> TicketPredictionService:
    """Retrieve the loaded TicketPredictionService from FastAPI app state."""
    service: TicketPredictionService | None = getattr(request.app.state, "prediction_service", None)
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction service is not initialized.",
        )
    return service


def serialize_ticket(ticket: Ticket) -> dict:
    """Convert a SQLAlchemy Ticket ORM object into a clean API response dict."""
    try:
        explanation: List[str] = json.loads(ticket.explanation) if ticket.explanation else []
    except json.JSONDecodeError:
        explanation = [ticket.explanation] if ticket.explanation else []

    top_predictions = [
        {
            "intent": pred.intent,
            "intent_label": format_intent_label(pred.intent),
            "confidence": round(float(pred.confidence), 4),
        }
        for pred in sorted(ticket.predictions, key=lambda p: p.rank)
    ]

    return {
        "id": ticket.id,
        "customer_message": ticket.customer_message,
        "predicted_intent": ticket.predicted_intent,
        "predicted_intent_label": format_intent_label(ticket.predicted_intent),
        "confidence": round(float(ticket.confidence), 4),
        "priority": ticket.priority,
        "priority_source": ticket.priority_source,
        "low_confidence": bool(ticket.low_confidence),
        "explanation": explanation,
        "recommended_next_action": ticket.recommended_next_action,
        "status": ticket.status,
        "created_at": ticket.created_at,
        "top_predictions": top_predictions,
        "feedback_entries": ticket.feedback_entries,
    }
