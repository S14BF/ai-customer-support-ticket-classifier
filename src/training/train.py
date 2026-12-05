"""Model training, validation comparison, and Joblib persistence for BANKING77."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import MODEL_ARTIFACT_PATH, MODELS_DIR, RANDOM_SEED
from src.data.loader import load_banking77_splits
from src.preprocessing.text_cleaner import SupportTextCleaner
from src.training.evaluate import (
    evaluate_classifier,
    plot_model_comparison,
    plot_top_confusion_matrix,
    save_classification_report,
    save_comparison_summary,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_candidate_pipelines() -> Dict[str, Pipeline]:
    """Construct Scikit-learn Pipelines for fair, leakage-free model comparison.

    Every pipeline embeds `SupportTextCleaner` and `TfidfVectorizer` so that
    TF-IDF vocabulary and IDF weights are learned strictly on training data.
    LinearSVC is wrapped in CalibratedClassifierCV so it exposes calibrated
    `predict_proba` probabilities for top-3 confidence scoring.
    """
    tfidf_params = {
        "ngram_range": (1, 2),
        "min_df": 2,
        "max_df": 0.95,
        "sublinear_tf": True,
        "max_features": 25000,
    }

    candidates = {
        "Multinomial Naive Bayes": Pipeline([
            ("cleaner", SupportTextCleaner()),
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf", MultinomialNB(alpha=0.25)),
        ]),
        "Logistic Regression": Pipeline([
            ("cleaner", SupportTextCleaner()),
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf", LogisticRegression(C=4.0, max_iter=1500, random_state=RANDOM_SEED)),
        ]),
        "Linear SVM (Calibrated)": Pipeline([
            ("cleaner", SupportTextCleaner()),
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            (
                "clf",
                CalibratedClassifierCV(
                    estimator=LinearSVC(C=1.0, random_state=RANDOM_SEED),
                    cv=3,
                    method="sigmoid",
                ),
            ),
        ]),
    }
    return candidates


def train_and_select_best_model() -> Tuple[str, List[Dict[str, Any]]]:
    """Train candidate models on BANKING77, compare them, and persist the best one."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train_full_df, test_df = load_banking77_splits()

    # Create stratified validation split from training set (never touch test set for model selection)
    X_train, X_val, y_train, y_val = train_test_split(
        train_full_df["text"],
        train_full_df["intent"],
        test_size=0.15,
        stratify=train_full_df["intent"],
        random_state=RANDOM_SEED,
    )
    X_test = test_df["text"]
    y_test = test_df["intent"]

    logger.info(
        "Dataset splits — train: %d | validation: %d | test: %d | classes: %d",
        len(X_train),
        len(X_val),
        len(X_test),
        y_train.nunique(),
    )

    candidates = build_candidate_pipelines()
    validation_scores: Dict[str, float] = {}
    test_results: List[Dict[str, Any]] = []
    fitted_pipelines: Dict[str, Pipeline] = {}
    test_predictions: Dict[str, Any] = {}

    for name, pipeline in candidates.items():
        logger.info("Training %s...", name)
        pipeline.fit(X_train, y_train)

        val_pred = pipeline.predict(X_val)
        val_metrics = evaluate_classifier(name, y_val, val_pred)
        validation_scores[name] = val_metrics["f1_macro"]

        test_pred = pipeline.predict(X_test)
        test_metrics = evaluate_classifier(name, y_test, test_pred)
        test_metrics["val_f1_macro"] = val_metrics["f1_macro"]
        test_metrics["val_accuracy"] = val_metrics["accuracy"]

        test_results.append(test_metrics)
        fitted_pipelines[name] = pipeline
        test_predictions[name] = test_pred

        logger.info(
            "%s — Val Macro F1: %.4f | Test Accuracy: %.4f | Test Macro F1: %.4f",
            name,
            val_metrics["f1_macro"],
            test_metrics["accuracy"],
            test_metrics["f1_macro"],
        )

    # Select best model strictly based on validation Macro F1
    best_model_name = max(validation_scores, key=validation_scores.get)
    logger.info("Selected best model based on validation Macro F1: %s", best_model_name)

    # Refit the winning architecture on full training split (train + val) before final artifact export
    best_pipeline = build_candidate_pipelines()[best_model_name]
    best_pipeline.fit(train_full_df["text"], train_full_df["intent"])

    # Evaluate final exported pipeline on held-out test set
    final_test_pred = best_pipeline.predict(X_test)
    final_test_metrics = evaluate_classifier(best_model_name, y_test, final_test_pred)
    for row in test_results:
        if row["model_name"] == best_model_name:
            row["final_full_train_test_accuracy"] = final_test_metrics["accuracy"]
            row["final_full_train_test_f1_macro"] = final_test_metrics["f1_macro"]

    # Save complete pipeline + separate vectorizer & classifier for full transparency
    joblib.dump(best_pipeline, MODEL_ARTIFACT_PATH)
    joblib.dump(best_pipeline.named_steps["tfidf"], MODELS_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(best_pipeline.named_steps["clf"], MODELS_DIR / "best_classifier.joblib")

    save_classification_report(y_test, final_test_pred)
    plot_model_comparison(test_results)
    plot_top_confusion_matrix(y_test, final_test_pred, top_n=15)
    save_comparison_summary(
        best_model_name=best_model_name,
        results=test_results,
        train_size=len(X_train),
        val_size=len(X_val),
        test_size=len(X_test),
        num_classes=int(train_full_df["intent"].nunique()),
    )

    logger.info("Exported winning pipeline to %s", MODEL_ARTIFACT_PATH)
    return best_model_name, test_results
