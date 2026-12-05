"""CLI script to download and validate the real BANKING77 dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly as `python scripts/download_dataset.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import download_banking77, load_banking77_splits
from src.utils.logger import get_logger

logger = get_logger("download_dataset")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the official PolyAI BANKING77 dataset.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download dataset files even if they already exist locally.",
    )
    args = parser.parse_args()

    train_path, test_path = download_banking77(force=args.force)
    train_df, test_df = load_banking77_splits()

    logger.info("Train file: %s (%d rows)", train_path, len(train_df))
    logger.info("Test file : %s (%d rows)", test_path, len(test_df))
    logger.info("Unique classes: %d", train_df["intent"].nunique())


if __name__ == "__main__":
    main()
