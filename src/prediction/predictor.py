"""Reusable ML prediction, explanation, and confidence-checking service."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np

from src.config import (
    CONFIDENCE_THRESHOLD,
    MAX_MESSAGE_LENGTH,
    MIN_MESSAGE_LENGTH,
    MODEL_ARTIFACT_PATH,
    MODEL_METRICS_PATH,
)
from src.data.loader import format_intent_label
from src.prediction.priority_rules import evaluate_priority
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ModelNotLoadedError(RuntimeError):
    """Raised when the trained ML pipeline artifact is unavailable."""


class InvalidTicketInputError(ValueError):
    """Raised when customer input fails length or content validation."""


class TicketPredictionService:
    """Loads the trained Scikit-learn pipeline and performs explainable inference."""

    def __init__(
        self,
        model_path: Path | None = None,
        confidence_threshold: float | None = None,
    ) -> None:
        self.model_path = model_path or MODEL_ARTIFACT_PATH
        self.confidence_threshold = (
            CONFIDENCE_THRESHOLD if confidence_threshold is None else confidence_threshold
        )
        self.pipeline = None
        self._load_model()

    def _load_model(self) -> None:
        if not self.model_path.exists():
            logger.warning("Model artifact not found at %s", self.model_path)
            self.pipeline = None
            return
        self.pipeline = joblib.load(self.model_path)
        logger.info("Loaded ML pipeline from %s", self.model_path)

    @property
    def is_ready(self) -> bool:
        return self.pipeline is not None

    def get_classes(self) -> List[str]:
        if not self.is_ready:
            return []
        return [str(c) for c in self.pipeline.classes_]

    @staticmethod
    def validate_message(message: str) -> str:
        if not isinstance(message, str):
            raise InvalidTicketInputError("Customer message must be text.")
        cleaned = message.strip()
        if len(cleaned) < MIN_MESSAGE_LENGTH:
            raise InvalidTicketInputError(
                f"Customer message is too short. Please enter at least {MIN_MESSAGE_LENGTH} characters."
            )
        if len(cleaned) > MAX_MESSAGE_LENGTH:
            raise InvalidTicketInputError(
                f"Customer message exceeds the {MAX_MESSAGE_LENGTH}-character safety limit."
            )
        return cleaned

    def _extract_contributing_terms(self, message: str, predicted_intent: str, top_k: int = 5) -> List[str]:
        """Extract top n-gram terms in the input message driving the predicted class."""
        if not self.is_ready:
            return []

        cleaner = self.pipeline.named_steps.get("cleaner")
        vectorizer = self.pipeline.named_steps.get("tfidf")
        clf = self.pipeline.named_steps.get("clf")
        if vectorizer is None or clf is None:
            return []

        cleaned_input = cleaner.transform([message]) if cleaner is not None else [message]
        X_vec = vectorizer.transform(cleaned_input)
        nonzero_indices = X_vec.nonzero()[1]
        if len(nonzero_indices) == 0:
            return []

        feature_names = vectorizer.get_feature_names_out()
        classes = list(self.pipeline.classes_)
        if predicted_intent not in classes:
            return []
        class_idx = classes.index(predicted_intent)

        # Compute per-feature contribution using model weights when linear/NB
        weights: np.ndarray | None = None
        if hasattr(clf, "coef_"):
            weights = clf.coef_[class_idx]
        elif hasattr(clf, "feature_log_prob_"):
            weights = clf.feature_log_prob_[class_idx]
        elif hasattr(clf, "calibrated_classifiers_"):
            # CalibratedClassifierCV wraps base LinearSVC estimators across CV folds
            fold_coefs = []
            for cal in clf.calibrated_classifiers_:
                est = getattr(cal, "estimator", None) or getattr(cal, "base_estimator", None)
                if est is not None and hasattr(est, "coef_"):
                    fold_coefs.append(est.coef_[class_idx])
            if fold_coefs:
                weights = np.mean(fold_coefs, axis=0)

        scored_terms = []
        for idx in nonzero_indices:
            tfidf_val = float(X_vec[0, idx])
            weight_val = float(weights[idx]) if weights is not None else 1.0
            score = tfidf_val * weight_val if weights is not None else tfidf_val
            scored_terms.append((score, str(feature_names[idx])))

        scored_terms.sort(key=lambda item: item[0], reverse=True)
        # Prefer positively contributing terms; fall back to highest TF-IDF terms if all negative
        positive = [term for score, term in scored_terms if score > 0]
        chosen = positive[:top_k] if positive else [term for _, term in scored_terms[:top_k]]
        return chosen

    def predict(self, customer_message: str, top_n: int = 3) -> Dict[str, Any]:
        """Predict top-N intents, confidence, priority recommendation, and explanations."""
        if not self.is_ready:
            raise ModelNotLoadedError(
                "Trained classification model is not available. Run `python scripts/train_model.py` first."
            )

        message = self.validate_message(customer_message)
        probs = self.pipeline.predict_proba([message])[0]
        classes = [str(c) for c in self.pipeline.classes_]

        ranked_indices = np.argsort(probs)[::-1][:top_n]
        top_predictions = [
            {
                "intent": classes[idx],
                "intent_label": format_intent_label(classes[idx]),
                "confidence": round(float(probs[idx]), 4),
            }
            for idx in ranked_indices
        ]

        predicted_intent = top_predictions[0]["intent"]
        confidence = top_predictions[0]["confidence"]
        low_confidence = confidence < self.confidence_threshold
        review_notice = (
            "Low-confidence prediction — human review recommended."
            if low_confidence
            else "Confidence meets threshold — automated routing ready for agent verification."
        )

        contributing_terms = self._extract_contributing_terms(message, predicted_intent, top_k=5)
        priority_decision = evaluate_priority(
            predicted_intent=predicted_intent,
            customer_message=message,
            low_confidence=low_confidence,
        )

        explanation_points: List[str] = []
        if contributing_terms:
            quoted_terms = ", ".join(f'"{t}"' for t in contributing_terms)
            explanation_points.append(f"Key customer phrasing matched: {quoted_terms}.")
        else:
            explanation_points.append("Prediction based on overall similarity to BANKING77 support patterns.")
        explanation_points.extend(priority_decision.reasons)

        return {
            "customer_message": message,
            "predicted_intent": predicted_intent,
            "predicted_intent_label": format_intent_label(predicted_intent),
            "confidence": confidence,
            "low_confidence": low_confidence,
            "review_notice": review_notice,
            "confidence_threshold": self.confidence_threshold,
            "top_predictions": top_predictions,
            "contributing_terms": contributing_terms,
            "explanation": explanation_points,
            "priority": priority_decision.priority,
            "priority_source": priority_decision.priority_source,
            "recommended_next_action": priority_decision.recommended_next_action,
            "disclaimer": "AI predictions are probabilistic decision-support aids and are not guaranteed.",
        }

    @staticmethod
    def get_model_metadata() -> Dict[str, Any]:
        """Return saved training/evaluation benchmark metrics if available."""
        if not MODEL_METRICS_PATH.exists():
            return {}
        return json.loads(MODEL_METRICS_PATH.read_text(encoding="utf-8"))
