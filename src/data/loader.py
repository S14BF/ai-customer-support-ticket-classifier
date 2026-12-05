"""Dataset loading, downloading, and validation utilities for BANKING77."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

from src.config import (
    DATASET_NAME,
    LABEL_MAPPING_PATH,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    ensure_directories,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

TRAIN_RAW_FILE = RAW_DATA_DIR / "banking77_train.csv"
TEST_RAW_FILE = RAW_DATA_DIR / "banking77_test.csv"
PROCESSED_LABEL_FILE = PROCESSED_DATA_DIR / "label_mapping.json"

# Official PolyAI BANKING77 fallback URLs (PolyAI GitHub repository)
POLYAI_GITHUB_TRAIN_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv"
)
POLYAI_GITHUB_TEST_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv"
)


class DatasetNotFoundError(FileNotFoundError):
    """Raised when local BANKING77 dataset files are missing."""


def format_intent_label(raw_label: str) -> str:
    """Convert snake_case intent name into readable Title Case text."""
    return raw_label.replace("_", " ").strip().title()


def download_banking77(force: bool = False) -> Tuple[Path, Path]:
    """Download the official PolyAI BANKING77 dataset into data/raw/.

    Attempts Hugging Face `datasets` first (`PolyAI/banking77`) and falls back
    to PolyAI's official GitHub CSV files if Hugging Face Hub is unreachable.
    """
    ensure_directories()

    if not force and TRAIN_RAW_FILE.exists() and TEST_RAW_FILE.exists():
        logger.info("BANKING77 dataset already exists locally in %s", RAW_DATA_DIR)
        return TRAIN_RAW_FILE, TEST_RAW_FILE

    train_df: pd.DataFrame | None = None
    test_df: pd.DataFrame | None = None
    label_names: list[str] = []

    try:
        from datasets import load_dataset

        logger.info("Downloading %s from Hugging Face Datasets...", DATASET_NAME)
        dataset = load_dataset(DATASET_NAME)
        label_feature = dataset["train"].features["label"]
        label_names = list(label_feature.names)

        train_df = dataset["train"].to_pandas()
        test_df = dataset["test"].to_pandas()

        train_df["intent"] = train_df["label"].map(lambda idx: label_names[int(idx)])
        test_df["intent"] = test_df["label"].map(lambda idx: label_names[int(idx)])
        train_df = train_df[["text", "label", "intent"]]
        test_df = test_df[["text", "label", "intent"]]
    except Exception as hf_exc:
        logger.warning("Hugging Face download unavailable (%s). Trying PolyAI official GitHub CSVs...", hf_exc)
        train_raw = pd.read_csv(POLYAI_GITHUB_TRAIN_URL)
        test_raw = pd.read_csv(POLYAI_GITHUB_TEST_URL)

        train_raw = train_raw.rename(columns={"category": "intent"})
        test_raw = test_raw.rename(columns={"category": "intent"})
        label_names = sorted(train_raw["intent"].unique().tolist())
        intent_to_id = {name: idx for idx, name in enumerate(label_names)}

        train_raw["label"] = train_raw["intent"].map(intent_to_id)
        test_raw["label"] = test_raw["intent"].map(intent_to_id)
        train_df = train_raw[["text", "label", "intent"]]
        test_df = test_raw[["text", "label", "intent"]]

    train_df.to_csv(TRAIN_RAW_FILE, index=False)
    test_df.to_csv(TEST_RAW_FILE, index=False)

    label_mapping: Dict[str, str] = {
        str(idx): name for idx, name in enumerate(label_names)
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_LABEL_FILE.write_text(json.dumps(label_mapping, indent=2), encoding="utf-8")
    LABEL_MAPPING_PATH.write_text(json.dumps(label_mapping, indent=2), encoding="utf-8")

    logger.info(
        "Saved BANKING77 train (%d rows) and test (%d rows) with %d intent classes.",
        len(train_df),
        len(test_df),
        len(label_names),
    )
    return TRAIN_RAW_FILE, TEST_RAW_FILE


def load_banking77_splits() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load local BANKING77 train and test DataFrames with validation."""
    if not TRAIN_RAW_FILE.exists() or not TEST_RAW_FILE.exists():
        raise DatasetNotFoundError(
            "BANKING77 dataset files were not found in data/raw/. "
            "Run `python scripts/download_dataset.py` first."
        )

    train_df = pd.read_csv(TRAIN_RAW_FILE)
    test_df = pd.read_csv(TEST_RAW_FILE)

    required_cols = {"text", "label", "intent"}
    for name, df in (("train", train_df), ("test", test_df)):
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"BANKING77 {name} file missing required columns: {sorted(missing_cols)}")

    train_df = train_df.dropna(subset=["text", "intent"]).copy()
    test_df = test_df.dropna(subset=["text", "intent"]).copy()
    train_df["text"] = train_df["text"].astype(str)
    test_df["text"] = test_df["text"].astype(str)
    return train_df, test_df


def load_label_mapping() -> Dict[int, str]:
    """Load integer-to-intent mapping JSON if present."""
    for path in (LABEL_MAPPING_PATH, PROCESSED_LABEL_FILE):
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            return {int(k): str(v) for k, v in raw.items()}
    return {}
