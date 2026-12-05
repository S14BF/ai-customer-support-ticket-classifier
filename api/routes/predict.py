"""Prediction-only endpoint (does not persist ticket to database)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from api.dependencies import get_prediction_service
from api.schemas.ticket_schemas import PredictionResponse, TicketPredictRequest
from src.prediction.predictor import (
    InvalidTicketInputError,
    ModelNotLoadedError,
    TicketPredictionService,
)

router = APIRouter(tags=["Prediction"])


@router.post("/predict", response_model=PredictionResponse, summary="Classify a support message without saving")
def predict_ticket_intent(
    payload: TicketPredictRequest,
    service: TicketPredictionService = Depends(get_prediction_service),
) -> PredictionResponse:
    try:
        result = service.predict(payload.customer_message)
        return PredictionResponse(**result)
    except InvalidTicketInputError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ModelNotLoadedError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
