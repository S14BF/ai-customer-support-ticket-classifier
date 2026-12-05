"""Pydantic v2 request and response schemas for the FastAPI service."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.config import MAX_MESSAGE_LENGTH, MIN_MESSAGE_LENGTH


class TicketPredictRequest(BaseModel):
    customer_message: str = Field(
        ...,
        min_length=MIN_MESSAGE_LENGTH,
        max_length=MAX_MESSAGE_LENGTH,
        description="Raw customer support message text.",
        examples=["I was charged twice for the same transaction."],
    )

    @field_validator("customer_message")
    @classmethod
    def strip_and_validate_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < MIN_MESSAGE_LENGTH:
            raise ValueError(
                f"Customer message must contain at least {MIN_MESSAGE_LENGTH} non-whitespace characters."
            )
        if len(stripped) > MAX_MESSAGE_LENGTH:
            raise ValueError(
                f"Customer message must not exceed {MAX_MESSAGE_LENGTH} characters."
            )
        return stripped


class TopPredictionItem(BaseModel):
    intent: str
    intent_label: str
    confidence: float = Field(..., ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    customer_message: str
    predicted_intent: str
    predicted_intent_label: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    low_confidence: bool
    review_notice: str
    confidence_threshold: float
    top_predictions: List[TopPredictionItem]
    contributing_terms: List[str]
    explanation: List[str]
    priority: str
    priority_source: str
    recommended_next_action: str
    disclaimer: str


class PredictionRecordSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    intent: str
    confidence: float
    rank: int


class FeedbackRecordSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    ticket_id: int
    actual_intent: str
    agent_feedback: str
    created_at: datetime


class TicketResponse(BaseModel):
    id: int
    customer_message: str
    predicted_intent: str
    predicted_intent_label: str
    confidence: float
    priority: str
    priority_source: str
    low_confidence: bool
    explanation: List[str]
    recommended_next_action: str
    status: str
    created_at: datetime
    top_predictions: List[TopPredictionItem]
    feedback_entries: List[FeedbackRecordSchema] = []


class FeedbackCreateRequest(BaseModel):
    ticket_id: int = Field(..., gt=0, description="ID of the saved ticket.")
    actual_intent: str = Field(
        ...,
        min_length=2,
        max_length=120,
        description="Confirmed or corrected BANKING77 intent label.",
    )
    agent_feedback: str = Field(
        default="",
        max_length=1000,
        description="Optional agent notes explaining the correction.",
    )

    @field_validator("actual_intent")
    @classmethod
    def clean_intent(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("actual_intent cannot be empty.")
        return cleaned


class FeedbackCreateResponse(BaseModel):
    message: str
    feedback: FeedbackRecordSchema


class IntentCountItem(BaseModel):
    intent: str
    count: int


class DailyCountItem(BaseModel):
    date: str
    count: int


class AnalyticsResponse(BaseModel):
    total_tickets: int
    priority_counts: Dict[str, int]
    average_confidence: float
    low_confidence_count: int
    feedback_count: int
    intent_counts: List[IntentCountItem]
    confidence_scores: List[float]
    tickets_over_time: List[DailyCountItem]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    num_classes: int
    database_connected: bool
    environment: str


class ModelInfoResponse(BaseModel):
    model_loaded: bool
    classes: List[str]
    benchmark: Dict[str, Any]
    priority_disclaimer: str
