"""Build the processed long-format parquet from the raw Kaggle files.

Usage: uv run python scripts/prepare_data.py
"""

from __future__ import annotations

import logging
import time

from tsf import config
from tsf.data import build_long_dataset


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    start = time.perf_counter()
    df = build_long_dataset()
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.write_parquet(config.PROCESSED_FILE, compression="zstd")
    print(
        f"Wrote {config.PROCESSED_FILE.relative_to(config.PROJECT_ROOT)}: "
        f"{df.height:,} rows, {df['unique_id'].n_unique():,} households, "
        f"{df['ds'].min()} to {df['ds'].max()}, {time.perf_counter() - start:.0f}s"
    )


if __name__ == "__main__":
    main()
