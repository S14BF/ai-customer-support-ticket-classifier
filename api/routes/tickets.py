"""Ticket creation, listing, and detail endpoints."""

from __future__ import annotations

from datetime import date
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from api.dependencies import get_prediction_service, serialize_ticket
from api.schemas.ticket_schemas import TicketPredictRequest, TicketResponse
from src.database.db import get_db
from src.database.repository import (
    DatabaseOperationError,
    create_ticket_with_predictions,
    get_ticket_by_id,
    list_tickets,
)
from src.prediction.predictor import (
    InvalidTicketInputError,
    ModelNotLoadedError,
    TicketPredictionService,
)

router = APIRouter(prefix="/tickets", tags=["Tickets"])


@router.post(
    "",
    response_model=TicketResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Classify and save a support ticket",
)
def create_ticket(
    payload: TicketPredictRequest,
    db: Session = Depends(get_db),
    service: TicketPredictionService = Depends(get_prediction_service),
) -> TicketResponse:
    try:
        prediction_result = service.predict(payload.customer_message)
        ticket = create_ticket_with_predictions(db, prediction_result)
        return TicketResponse(**serialize_ticket(ticket))
    except InvalidTicketInputError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ModelNotLoadedError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except DatabaseOperationError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc


@router.get("", response_model=List[TicketResponse], summary="Retrieve saved ticket history with optional filters")
def get_tickets(
    search: Optional[str] = Query(default=None, max_length=200),
    intent: Optional[str] = Query(default=None, max_length=120),
    priority: Optional[str] = Query(default=None, pattern="^(HIGH|MEDIUM|LOW)$"),
    start_date: Optional[date] = Query(default=None),
    end_date: Optional[date] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> List[TicketResponse]:
    try:
        tickets = list_tickets(
            db,
            search=search,
            intent=intent,
            priority=priority,
            start_date=start_date,
            end_date=end_date,
            limit=limit,
            offset=offset,
        )
        return [TicketResponse(**serialize_ticket(ticket)) for ticket in tickets]
    except DatabaseOperationError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc


@router.get("/{ticket_id}", response_model=TicketResponse, summary="Get details for a specific ticket")
def get_ticket(ticket_id: int, db: Session = Depends(get_db)) -> TicketResponse:
    if ticket_id <= 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Ticket ID must be positive.")
    try:
        ticket = get_ticket_by_id(db, ticket_id)
    except DatabaseOperationError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc

    if ticket is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Ticket #{ticket_id} was not found.")
    return TicketResponse(**serialize_ticket(ticket))
