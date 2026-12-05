"""Unit tests for model loading, prediction, confidence, and validation."""

from __future__ import annotations

from pathlib import Path
import pytest

from src.config import MAX_MESSAGE_LENGTH
from src.prediction.predictor import (
    InvalidTicketInputError,
    ModelNotLoadedError,
    TicketPredictionService,
)


def test_prediction_service_loads_trained_model(prediction_service: TicketPredictionService) -> None:
    assert prediction_service.is_ready is True
    assert len(prediction_service.get_classes()) == 77


def test_normal_prediction_returns_top3_and_explanation(prediction_service: TicketPredictionService) -> None:
    result = prediction_service.predict("I was charged twice for the same card transaction.")
    assert result["predicted_intent"] == "transaction_charged_twice"
    assert 0.0 < result["confidence"] <= 1.0
    assert len(result["top_predictions"]) == 3
    assert result["top_predictions"][0]["confidence"] >= result["top_predictions"][1]["confidence"]
    assert len(result["explanation"]) >= 1
    assert result["priority"] in {"HIGH", "MEDIUM", "LOW"}


def test_empty_message_raises_validation_error(prediction_service: TicketPredictionService) -> None:
    with pytest.raises(InvalidTicketInputError):
        prediction_service.predict("   ")


def test_extremely_long_message_raises_validation_error(prediction_service: TicketPredictionService) -> None:
    oversized = "a " * (MAX_MESSAGE_LENGTH + 50)
    with pytest.raises(InvalidTicketInputError):
        prediction_service.predict(oversized)


def test_low_confidence_prediction_triggers_human_review_flag() -> None:
    strict_service = TicketPredictionService(confidence_threshold=0.9999)
    result = strict_service.predict("hello there question about something")
    assert result["low_confidence"] is True
    assert "human review recommended" in result["review_notice"].lower()


def test_missing_model_file_raises_friendly_error(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.joblib"
    service = TicketPredictionService(model_path=missing_path)
    assert service.is_ready is False
    with pytest.raises(ModelNotLoadedError):
        service.predict("Where is my card?")
