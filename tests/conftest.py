"""Shared pytest fixtures for isolated DB and FastAPI testing."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.main import create_app
from src.database.db import Base, get_db
from src.prediction.predictor import TicketPredictionService


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    """Provide a fresh, isolated in-memory SQLite session per test."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)


@pytest.fixture(scope="session")
def prediction_service() -> TicketPredictionService:
    """Load the trained BANKING77 prediction service once per test session."""
    return TicketPredictionService()


@pytest.fixture()
def api_client(
    db_session: Session,
    prediction_service: TicketPredictionService,
) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient wired to the isolated in-memory SQLite session."""
    app = create_app(prediction_service=prediction_service)

    def _override_get_db() -> Generator[Session, None, None]:
        yield db_session

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()
