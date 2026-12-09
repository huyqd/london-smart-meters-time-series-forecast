"""Download the raw London smart meters dataset from Kaggle.

Credentials are read by the Kaggle client from ~/.kaggle/kaggle.json (or the
KAGGLE_USERNAME / KAGGLE_KEY environment variables). They are never printed.

Usage: uv run python scripts/download_data.py
"""

from __future__ import annotations

import subprocess
import sys

from tsf import config

SENTINEL = config.RAW_DIR / "halfhourly_dataset" / "halfhourly_dataset" / "block_0.csv"


def main() -> int:
    if SENTINEL.exists():
        print(f"Raw data already present in {config.RAW_DIR}, nothing to do.")
        return 0
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "datasets", "download", "-d", config.KAGGLE_DATASET, "-p", str(config.RAW_DIR), "--unzip"]
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
