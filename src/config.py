"""Centralized configuration for paths, ML thresholds, API, and database settings."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Resolve repository root cleanly regardless of working directory
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Load environment variables from .env if present (never overrides system env)
load_dotenv(PROJECT_ROOT / ".env")

# Directory paths
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
SCREENSHOTS_DIR: Path = PROJECT_ROOT / "screenshots"

# Artifact paths
MODEL_ARTIFACT_PATH: Path = MODELS_DIR / "best_intent_pipeline.joblib"
LABEL_MAPPING_PATH: Path = MODELS_DIR / "label_mapping.json"
MODEL_METRICS_PATH: Path = MODELS_DIR / "model_comparison.json"

# Dataset settings
DATASET_NAME: str = "PolyAI/banking77"
RANDOM_SEED: int = 42

# Prediction & validation settings
CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.55"))
MIN_MESSAGE_LENGTH: int = int(os.getenv("MIN_MESSAGE_LENGTH", "3"))
MAX_MESSAGE_LENGTH: int = int(os.getenv("MAX_MESSAGE_LENGTH", "2000"))

# Database settings
DEFAULT_DB_PATH: Path = PROJECT_ROOT / "tickets.db"
DATABASE_URL: str = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH}")

# API settings
API_HOST: str = os.getenv("API_HOST", "127.0.0.1")
API_PORT: int = int(os.getenv("API_PORT", "8000"))
API_BASE_URL: str = os.getenv("API_BASE_URL", f"http://{API_HOST}:{API_PORT}")
APP_ENV: str = os.getenv("APP_ENV", "development")


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    for directory in (RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, NOTEBOOKS_DIR, SCREENSHOTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
