"""CLI script to train and benchmark BANKING77 classifiers."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import download_banking77
from src.training.train import train_and_select_best_model
from src.utils.logger import get_logger

logger = get_logger("train_model")


def main() -> None:
    download_banking77(force=False)
    best_model_name, results = train_and_select_best_model()
    logger.info("Training finished. Best model: %s", best_model_name)
    for item in results:
        logger.info(
            "  %-25s | Acc: %.4f | Macro F1: %.4f | Weighted F1: %.4f",
            item["model_name"],
            item["accuracy"],
            item["f1_macro"],
            item["f1_weighted"],
        )


if __name__ == "__main__":
    main()
