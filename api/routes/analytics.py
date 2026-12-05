"""Aggregate ticket analytics endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from api.schemas.ticket_schemas import AnalyticsResponse
from src.database.db import get_db
from src.database.repository import DatabaseOperationError, get_analytics_summary

router = APIRouter(tags=["Analytics"])


@router.get("/analytics", response_model=AnalyticsResponse, summary="Get aggregate support ticket statistics")
def get_analytics(db: Session = Depends(get_db)) -> AnalyticsResponse:
    try:
        summary = get_analytics_summary(db)
        return AnalyticsResponse(**summary)
    except DatabaseOperationError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc
