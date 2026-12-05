"""FastAPI application entry point with lifespan setup and safe error handlers."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routes import analytics, feedback, health, predict, tickets
from src.database.db import init_db
from src.prediction.predictor import TicketPredictionService
from src.utils.logger import get_logger

logger = get_logger(__name__)


def create_app(prediction_service: TicketPredictionService | None = None) -> FastAPI:
    """Application factory enabling clean production startup and isolated testing."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        init_db()
        if not getattr(app.state, "prediction_service", None):
            app.state.prediction_service = prediction_service or TicketPredictionService()
        logger.info("FastAPI startup complete (model_ready=%s)", app.state.prediction_service.is_ready)
        yield

    app = FastAPI(
        title="AI Customer Support Ticket Classifier API",
        description=(
            "REST API for classifying customer banking support messages using a TF-IDF + "
            "Scikit-learn model trained on BANKING77, transparent rule-based priority "
            "recommendations, SQLite persistence, and human-in-the-loop feedback."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    if prediction_service is not None:
        app.state.prediction_service = prediction_service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:8501",
            "http://127.0.0.1:8501",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled API exception: %s", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An unexpected internal error occurred. Please try again later."},
        )

    app.include_router(health.router)
    app.include_router(predict.router)
    app.include_router(tickets.router)
    app.include_router(feedback.router)
    app.include_router(analytics.router)

    return app


app = create_app()
