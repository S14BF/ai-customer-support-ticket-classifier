"""Model evaluation metrics, comparison plots, and confusion matrix generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import MODEL_METRICS_PATH, MODELS_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)


def evaluate_classifier(
    model_name: str,
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    """Compute multi-class evaluation metrics focused on Macro F1 and Weighted F1."""
    accuracy = float(accuracy_score(y_true, y_pred))
    precision_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    return {
        "model_name": model_name,
        "accuracy": round(accuracy, 4),
        "precision_macro": round(precision_macro, 4),
        "recall_macro": round(recall_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "f1_weighted": round(f1_weighted, 4),
    }


def save_classification_report(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    output_path: Path | None = None,
) -> Path:
    """Save full per-intent classification report as JSON and plain text."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = output_path or (MODELS_DIR / "best_classification_report.json")
    report_dict = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    target.write_text(json.dumps(report_dict, indent=2), encoding="utf-8")

    text_report = classification_report(y_true, y_pred, zero_division=0)
    (MODELS_DIR / "best_classification_report.txt").write_text(text_report, encoding="utf-8")
    return target


def plot_model_comparison(
    results: List[Dict[str, Any]],
    output_path: Path | None = None,
) -> Path:
    """Create and save a grouped bar chart comparing candidate models."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = output_path or (MODELS_DIR / "model_comparison.png")

    df = pd.DataFrame(results)
    metrics_cols = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]
    melted = df.melt(id_vars=["model_name"], value_vars=metrics_cols, var_name="Metric", value_name="Score")
    metric_labels = {
        "accuracy": "Accuracy",
        "precision_macro": "Macro Precision",
        "recall_macro": "Macro Recall",
        "f1_macro": "Macro F1",
        "f1_weighted": "Weighted F1",
    }
    melted["Metric"] = melted["Metric"].map(metric_labels)

    plt.figure(figsize=(10, 5.5))
    sns.set_theme(style="whitegrid")
    ax = sns.barplot(data=melted, x="Metric", y="Score", hue="model_name", palette="viridis")
    ax.set_ylim(0, 1.05)
    ax.set_title("BANKING77 Model Comparison (Test Set)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.legend(title="Model", loc="lower right")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)

    plt.tight_layout()
    plt.savefig(target, dpi=160)
    plt.close()
    logger.info("Saved model comparison chart to %s", target)
    return target


def plot_top_confusion_matrix(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    top_n: int = 15,
    output_path: Path | None = None,
) -> Path:
    """Plot a readable confusion matrix for the top-N most confused/frequent intents."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = output_path or (MODELS_DIR / "confusion_matrix_top_intents.png")

    y_true_series = pd.Series(y_true).astype(str)
    y_pred_series = pd.Series(y_pred).astype(str)

    # Identify top_n classes with the most misclassifications (or highest frequency tie-breaker)
    errors = y_true_series[y_true_series != y_pred_series].value_counts()
    top_labels = errors.head(top_n).index.tolist()
    if len(top_labels) < top_n:
        remaining = [lbl for lbl in y_true_series.value_counts().index if lbl not in top_labels]
        top_labels.extend(remaining[: top_n - len(top_labels)])

    mask = y_true_series.isin(top_labels) & y_pred_series.isin(top_labels)
    cm = confusion_matrix(y_true_series[mask], y_pred_series[mask], labels=top_labels)

    short_labels = [lbl.replace("_", " ")[:24] for lbl in top_labels]
    plt.figure(figsize=(11, 9))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=short_labels,
        yticklabels=short_labels,
        cbar_kws={"shrink": 0.8},
    )
    plt.title(f"Confusion Matrix — Top {len(top_labels)} Challenging Intents", fontsize=13, fontweight="bold")
    plt.xlabel("Predicted Intent")
    plt.ylabel("Actual Intent")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(target, dpi=160)
    plt.close()
    logger.info("Saved confusion matrix plot to %s", target)
    return target


def save_comparison_summary(
    best_model_name: str,
    results: List[Dict[str, Any]],
    train_size: int,
    val_size: int,
    test_size: int,
    num_classes: int,
) -> Path:
    """Persist structured benchmark metrics JSON for API/UI consumption."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "PolyAI/banking77",
        "num_classes": num_classes,
        "splits": {
            "train": train_size,
            "validation": val_size,
            "test": test_size,
        },
        "selection_metric": "f1_macro",
        "best_model": best_model_name,
        "models": results,
    }
    MODEL_METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved benchmark comparison summary to %s", MODEL_METRICS_PATH)
    return MODEL_METRICS_PATH
