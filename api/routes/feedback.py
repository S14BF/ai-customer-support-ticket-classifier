"""Human-in-the-loop agent feedback endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from api.schemas.ticket_schemas import FeedbackCreateRequest, FeedbackCreateResponse, FeedbackRecordSchema
from src.database.db import get_db
from src.database.repository import DatabaseOperationError, create_feedback

router = APIRouter(tags=["Feedback"])


@router.post(
    "/feedback",
    response_model=FeedbackCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit human-in-the-loop intent confirmation or correction",
)
def submit_feedback(
    payload: FeedbackCreateRequest,
    db: Session = Depends(get_db),
) -> FeedbackCreateResponse:
    try:
        entry = create_feedback(
            db,
            ticket_id=payload.ticket_id,
            actual_intent=payload.actual_intent,
            agent_feedback=payload.agent_feedback,
        )
    except DatabaseOperationError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc

    if entry is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ticket #{payload.ticket_id} was not found.",
        )

    return FeedbackCreateResponse(
        message="Feedback recorded for future offline model retraining.",
        feedback=FeedbackRecordSchema.model_validate(entry),
    )
