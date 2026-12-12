"""Paths and the shared evaluation protocol.

Every chapter imports its constants from here so that results stay comparable.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path


def _find_project_root() -> Path:
    """Walk up from this file until the folder holding pyproject.toml is found.

    Quarto runs each chapter with its own folder as the working directory, so
    relative paths such as ``data/...`` are not safe.
    """
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists():
            return parent
    raise RuntimeError("Could not locate the project root (pyproject.toml).")


PROJECT_ROOT = _find_project_root()
DATA_DIR = PROJECT_ROOT / "data" / "london_smart_meters"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_FILE = PROCESSED_DIR / "blocks_0-7_long.parquet"

KAGGLE_DATASET = "jeanmidev/smart-meters-in-london"
BLOCKS = tuple(f"block_{i}" for i in range(8))

# Window kept from the raw data. The original notebooks start on 2012-01-01 and
# end on the last full day of the raw data (2014-02-27 23:30).
START = datetime(2012, 1, 1)
END_EXCLUSIVE = datetime(2014, 2, 28)

# Series and block used by most chapters.
DEFAULT_ID = "MAC000193"
DEFAULT_BLOCK = "block_7"

# Evaluation protocol.
FREQ = "30m"  # polars-style frequency string used with Nixtla and polars frames
SEASON_LENGTH = 48  # one day of half-hourly observations
WEEK_LENGTH = 336  # one week
H = 48  # forecast horizon: one day ahead
N_WINDOWS = 1
STEP_SIZE = 48
LEVELS = [80, 95]
SEED = 42

# Protocols are the unit of comparison: only runs from the same protocol are ranked together.
PROTOCOLS = {
    "single-h48": dict(ids=[DEFAULT_ID], h=H, n_windows=1, step_size=STEP_SIZE),
    "single-h48-cv10": dict(ids=[DEFAULT_ID], h=H, n_windows=10, step_size=STEP_SIZE),
    "block7-h48": dict(ids=DEFAULT_BLOCK, h=H, n_windows=1, step_size=STEP_SIZE),
}

# Deep learning chapters fix the PyTorch thread count: results of multi-threaded training depend slightly on it,
# so a fixed value keeps numbers repeatable between renders and machines with enough cores.
TORCH_THREADS = 2
