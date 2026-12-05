"""Offline retraining workflow combining BANKING77 with verified human feedback.

Feedback collected in SQLite is never used to blindly mutate a live model on
single samples. Instead, engineers run this batch script periodically to audit
verified agent corrections, merge them with BANKING77, and re-benchmark before
promoting a new Joblib artifact.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
from sqlalchemy import select

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODEL_ARTIFACT_PATH
from src.data.loader import load_banking77_splits
from src.database.db import SessionLocal, init_db
from src.database.models import Feedback, Ticket
from src.training.evaluate import evaluate_classifier
from src.training.train import build_candidate_pipelines
from src.utils.logger import get_logger

logger = get_logger("retrain_from_feedback")


def export_verified_feedback_dataset() -> pd.DataFrame:
    """Extract (text, actual_intent) pairs from reviewed tickets in SQLite."""
    init_db()
    with SessionLocal() as db:
        rows = db.execute(
            select(Ticket.customer_message, Feedback.actual_intent)
            .join(Feedback, Feedback.ticket_id == Ticket.id)
        ).all()

    if not rows:
        return pd.DataFrame(columns=["text", "intent"])

    return pd.DataFrame(rows, columns=["text", "intent"]).drop_duplicates()


def main() -> None:
    train_df, test_df = load_banking77_splits()
    feedback_df = export_verified_feedback_dataset()

    if feedback_df.empty:
        logger.info("No human feedback records found in SQLite yet. Nothing to merge.")
        return

    logger.info("Found %d unique verified feedback samples.", len(feedback_df))
    combined_train = pd.concat([train_df[["text", "intent"]], feedback_df], ignore_index=True)

    # Retrain Linear SVM (Calibrated) candidate and benchmark on held-out BANKING77 test set
    pipeline = build_candidate_pipelines()["Linear SVM (Calibrated)"]
    pipeline.fit(combined_train["text"], combined_train["intent"])
    preds = pipeline.predict(test_df["text"])
    metrics = evaluate_classifier("Linear SVM + Feedback", test_df["intent"], preds)
    logger.info("Retrained Test Accuracy: %.4f | Test Macro F1: %.4f", metrics["accuracy"], metrics["f1_macro"])

    candidate_path = MODEL_ARTIFACT_PATH.parent / "candidate_retrained_pipeline.joblib"
    joblib.dump(pipeline, candidate_path)
    logger.info("Saved candidate model to %s for validation review.", candidate_path)


if __name__ == "__main__":
    main()
