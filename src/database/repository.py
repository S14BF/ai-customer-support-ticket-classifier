"""Repository functions encapsulating all SQLAlchemy database reads and writes."""

from __future__ import annotations

import json
from datetime import date, datetime, time, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from src.database.models import Feedback, Prediction, Ticket


class DatabaseOperationError(RuntimeError):
    """Raised when a database query or transaction fails safely."""


def create_ticket_with_predictions(
    db: Session,
    prediction_result: Dict[str, Any],
    status: str = "open",
) -> Ticket:
    """Persist a classified ticket along with its top-N candidate predictions."""
    try:
        ticket = Ticket(
            customer_message=prediction_result["customer_message"],
            predicted_intent=prediction_result["predicted_intent"],
            confidence=float(prediction_result["confidence"]),
            priority=prediction_result["priority"],
            priority_source=prediction_result["priority_source"],
            low_confidence=bool(prediction_result["low_confidence"]),
            explanation=json.dumps(prediction_result.get("explanation", [])),
            recommended_next_action=prediction_result.get("recommended_next_action", ""),
            status=status,
        )
        db.add(ticket)
        db.flush()

        for rank_idx, item in enumerate(prediction_result.get("top_predictions", []), start=1):
            db.add(
                Prediction(
                    ticket_id=ticket.id,
                    intent=item["intent"],
                    confidence=float(item["confidence"]),
                    rank=rank_idx,
                )
            )

        db.commit()
        db.refresh(ticket)
        return get_ticket_by_id(db, ticket.id)  # type: ignore[return-value]
    except SQLAlchemyError as exc:
        db.rollback()
        raise DatabaseOperationError("Unable to save ticket to the database.") from exc


def list_tickets(
    db: Session,
    search: Optional[str] = None,
    intent: Optional[str] = None,
    priority: Optional[str] = None,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    limit: int = 100,
    offset: int = 0,
) -> List[Ticket]:
    """Query ticket history with optional parameterized filters."""
    try:
        stmt = (
            select(Ticket)
            .options(selectinload(Ticket.predictions), selectinload(Ticket.feedback_entries))
            .order_by(Ticket.created_at.desc(), Ticket.id.desc())
        )
        if search:
            stmt = stmt.where(Ticket.customer_message.ilike(f"%{search.strip()}%"))
        if intent:
            stmt = stmt.where(Ticket.predicted_intent == intent.strip())
        if priority:
            stmt = stmt.where(Ticket.priority == priority.strip().upper())
        if start_date:
            start_dt = datetime.combine(start_date, time.min, tzinfo=timezone.utc)
            stmt = stmt.where(Ticket.created_at >= start_dt)
        if end_date:
            end_dt = datetime.combine(end_date, time.max, tzinfo=timezone.utc)
            stmt = stmt.where(Ticket.created_at <= end_dt)

        stmt = stmt.offset(offset).limit(limit)
        return list(db.scalars(stmt).all())
    except SQLAlchemyError as exc:
        raise DatabaseOperationError("Unable to retrieve ticket history.") from exc


def get_ticket_by_id(db: Session, ticket_id: int) -> Optional[Ticket]:
    """Fetch a single ticket with its predictions and feedback entries."""
    try:
        stmt = (
            select(Ticket)
            .where(Ticket.id == ticket_id)
            .options(selectinload(Ticket.predictions), selectinload(Ticket.feedback_entries))
        )
        return db.scalars(stmt).first()
    except SQLAlchemyError as exc:
        raise DatabaseOperationError("Unable to retrieve ticket details.") from exc


def create_feedback(
    db: Session,
    ticket_id: int,
    actual_intent: str,
    agent_feedback: str = "",
) -> Optional[Feedback]:
    """Record human-in-the-loop intent correction/confirmation for a ticket."""
    try:
        ticket = db.get(Ticket, ticket_id)
        if ticket is None:
            return None

        entry = Feedback(
            ticket_id=ticket_id,
            actual_intent=actual_intent.strip(),
            agent_feedback=agent_feedback.strip(),
        )
        ticket.status = "reviewed"
        db.add(entry)
        db.commit()
        db.refresh(entry)
        return entry
    except SQLAlchemyError as exc:
        db.rollback()
        raise DatabaseOperationError("Unable to save feedback.") from exc


def get_analytics_summary(db: Session) -> Dict[str, Any]:
    """Aggregate KPI metrics and chart distributions across stored tickets."""
    try:
        total_tickets = int(db.scalar(select(func.count(Ticket.id))) or 0)
        avg_confidence = float(db.scalar(select(func.avg(Ticket.confidence))) or 0.0)
        low_confidence_count = int(
            db.scalar(select(func.count(Ticket.id)).where(Ticket.low_confidence.is_(True))) or 0
        )
        feedback_count = int(db.scalar(select(func.count(Feedback.id))) or 0)

        priority_rows = db.execute(
            select(Ticket.priority, func.count(Ticket.id)).group_by(Ticket.priority)
        ).all()
        priority_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
        for prio, cnt in priority_rows:
            priority_counts[str(prio)] = int(cnt)

        intent_rows = db.execute(
            select(Ticket.predicted_intent, func.count(Ticket.id))
            .group_by(Ticket.predicted_intent)
            .order_by(func.count(Ticket.id).desc())
            .limit(15)
        ).all()
        intent_counts = [
            {"intent": str(intent), "count": int(cnt)} for intent, cnt in intent_rows
        ]

        all_confidences = [float(c) for c in db.scalars(select(Ticket.confidence)).all()]
        daily_rows = db.execute(
            select(func.date(Ticket.created_at), func.count(Ticket.id))
            .group_by(func.date(Ticket.created_at))
            .order_by(func.date(Ticket.created_at))
        ).all()
        tickets_over_time = [
            {"date": str(day), "count": int(cnt)} for day, cnt in daily_rows if day is not None
        ]

        return {
            "total_tickets": total_tickets,
            "priority_counts": priority_counts,
            "average_confidence": round(avg_confidence, 4),
            "low_confidence_count": low_confidence_count,
            "feedback_count": feedback_count,
            "intent_counts": intent_counts,
            "confidence_scores": all_confidences,
            "tickets_over_time": tickets_over_time,
        }
    except SQLAlchemyError as exc:
        raise DatabaseOperationError("Unable to compute analytics summary.") from exc
