"""Health check and model metadata routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from sqlalchemy import text
from sqlalchemy.orm import Session

from api.dependencies import get_prediction_service
from api.schemas.ticket_schemas import HealthResponse, ModelInfoResponse
from src.config import APP_ENV
from src.database.db import get_db
from src.prediction.predictor import TicketPredictionService
from src.prediction.priority_rules import PRIORITY_SOURCE_LABEL

router = APIRouter(tags=["System & Model"])


@router.get("/health", response_model=HealthResponse, summary="Check API, model, and database health")
def health_check(request: Request, db: Session = Depends(get_db)) -> HealthResponse:
    service: TicketPredictionService | None = getattr(request.app.state, "prediction_service", None)
    model_loaded = bool(service and service.is_ready)
    num_classes = len(service.get_classes()) if model_loaded and service else 0

    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    overall = "healthy" if (model_loaded and db_ok) else "degraded"
    return HealthResponse(
        status=overall,
        model_loaded=model_loaded,
        num_classes=num_classes,
        database_connected=db_ok,
        environment=APP_ENV,
    )


@router.get("/model-info", response_model=ModelInfoResponse, summary="Get trained model metrics and classes")
def get_model_info(
    service: TicketPredictionService = Depends(get_prediction_service),
) -> ModelInfoResponse:
    return ModelInfoResponse(
        model_loaded=service.is_ready,
        classes=service.get_classes(),
        benchmark=service.get_model_metadata(),
        priority_disclaimer=PRIORITY_SOURCE_LABEL,
    )
