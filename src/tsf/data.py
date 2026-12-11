"""Build and load the London smart meters dataset in long format.

Long format means one row per household and half hour, with the columns Nixtla
expects (``unique_id``, ``ds``, ``y``) plus household, calendar and weather
attributes.
"""

from __future__ import annotations

import logging
from typing import Iterable

import polars as pl

from tsf import config

logger = logging.getLogger(__name__)

WEATHER_COLUMNS = [
    "visibility",
    "windBearing",
    "temperature",
    "dewPoint",
    "pressure",
    "apparentTemperature",
    "windSpeed",
    "precipType",
    "icon",
    "humidity",
    "summary",
]


# The Kaggle bank holiday file has day and month swapped for 8 of its 25 rows (all in 2012 and 2013,
# all with a day number of 12 or less). Each corrected date below is the real UK holiday named in the
# row (for example 2012-04-06 was Good Friday, not 2012-06-04). Keys are the dates as published.
HOLIDAY_DATE_FIXES = {
    "2012-02-01": "2012-01-02",  # New Year's Day (substitute day)
    "2012-04-06": "2012-06-04",  # Spring bank holiday (substitute day)
    "2012-05-06": "2012-06-05",  # Queen's Diamond Jubilee (extra bank holiday)
    "2012-06-04": "2012-04-06",  # Good Friday
    "2012-07-05": "2012-05-07",  # Early May bank holiday
    "2012-09-04": "2012-04-09",  # Easter Monday
    "2013-01-04": "2013-04-01",  # Easter Monday
    "2013-06-05": "2013-05-06",  # Early May bank holiday
}


def _read_block(block: str) -> pl.LazyFrame:
    path = config.RAW_DIR / "halfhourly_dataset" / "halfhourly_dataset" / f"{block}.csv"
    return (
        pl.scan_csv(path, infer_schema_length=0)  # read everything as text, parse below
        .select(
            pl.col("LCLid").alias("unique_id"),
            pl.col("tstp").str.slice(0, 19).str.to_datetime("%Y-%m-%d %H:%M:%S").alias("ds"),
            # values are padded with spaces and missing readings are the text "Null"
            pl.col("energy(kWh/hh)").str.strip_chars().cast(pl.Float64, strict=False).alias("y"),
            pl.lit(block).alias("file"),
        )
    )


def build_long_dataset(blocks: Iterable[str] = config.BLOCKS) -> pl.DataFrame:
    """Rebuild the processed dataset from the raw Kaggle files.

    Steps:
      1. read the half-hourly blocks and parse timestamps and values
      2. drop off-grid rows (extra meter events, all with a null reading)
      3. clip to the study window and deduplicate
      4. reindex every household to a complete 30-minute grid (missing = null)
      5. join household info, bank holidays and hourly weather
    """
    raw = pl.concat([_read_block(b) for b in blocks]).collect()

    on_grid = (pl.col("ds").dt.minute().is_in([0, 30])) & (pl.col("ds").dt.second() == 0)
    off_grid = raw.filter(~on_grid)
    non_null = off_grid.filter(pl.col("y").is_not_null()).height
    logger.info("Dropping %d off-grid rows (%d with a reading)", off_grid.height, non_null)
    if non_null:
        raise ValueError(f"{non_null} off-grid rows carry a reading; decide how to align them.")

    df = (
        raw.filter(on_grid)
        .filter((pl.col("ds") >= config.START) & (pl.col("ds") < config.END_EXCLUSIVE))
        .unique(["unique_id", "ds"], keep="first", maintain_order=True)
    )

    # Complete 30-minute grid per household, from its first to its last observation.
    grid = (
        df.group_by("unique_id")
        .agg(start=pl.col("ds").min(), end=pl.col("ds").max(), file=pl.col("file").first())
        .with_columns(ds=pl.datetime_ranges("start", "end", interval="30m"))
        .explode("ds")
        .select("unique_id", "ds", "file")
    )
    df = grid.join(df.select("unique_id", "ds", "y"), on=["unique_id", "ds"], how="left")

    info = pl.read_csv(config.RAW_DIR / "informations_households.csv").select(
        pl.col("LCLid").alias("unique_id"), "Acorn", "Acorn_grouped"
    )
    holidays = pl.read_csv(config.RAW_DIR / "uk_bank_holidays.csv", encoding="utf8-lossy").select(
        pl.col("Bank holidays").replace(HOLIDAY_DATE_FIXES).str.to_date("%Y-%m-%d").alias("date"),
        pl.col("Type").alias("holidays"),
    )
    weather = (
        pl.read_csv(config.RAW_DIR / "weather_hourly_darksky.csv")
        .with_columns(pl.col("time").str.to_datetime("%Y-%m-%d %H:%M:%S").alias("hour"))
        .drop("time")
    )

    df = (
        df.join(info, on="unique_id", how="left")
        .with_columns(pl.col("ds").dt.date().alias("date"), pl.col("ds").dt.truncate("1h").alias("hour"))
        .join(holidays, on="date", how="left")
        .join(weather, on="hour", how="left")  # hourly value shared by both half hours
        .drop("date", "hour")
        .select("unique_id", "ds", "y", "file", "Acorn", "Acorn_grouped", "holidays", *WEATHER_COLUMNS)
        .sort("unique_id", "ds")
    )
    return df


def load_long(blocks: Iterable[str] | None = (config.DEFAULT_BLOCK,), columns: list[str] | None = None) -> pl.DataFrame:
    """Load the processed dataset, optionally restricted to some blocks and columns.

    Missing readings are left as null. Use ``load_series`` for the cleaned series.
    """
    lf = pl.scan_parquet(config.PROCESSED_FILE)
    if blocks is not None:
        lf = lf.filter(pl.col("file").is_in(list(blocks)))
    if columns is not None:
        lf = lf.select(columns)
    return lf.collect()


def load_series(
    unique_id: str = config.DEFAULT_ID,
    with_exog: bool = False,
    fill: str | None = "forward",
) -> pl.DataFrame:
    """One household as ``unique_id, ds, y`` (plus weather columns if ``with_exog``).

    ``fill="forward"`` forward-fills the few missing readings, as the original
    notebooks did. ``fill=None`` keeps the nulls (used by the missing data chapter).
    """
    cols = ["unique_id", "ds", "y"] + (["temperature"] if with_exog is True else list(with_exog) if with_exog else [])
    df = pl.scan_parquet(config.PROCESSED_FILE).filter(pl.col("unique_id") == unique_id).select(cols).collect()
    if df.is_empty():
        raise KeyError(f"Unknown unique_id: {unique_id}")
    if fill == "forward":
        df = df.with_columns(pl.col("y").forward_fill())
    elif fill is not None:
        raise ValueError(f"Unsupported fill: {fill!r}")
    return df


def load_panel(
    block: str = config.DEFAULT_BLOCK,
    max_nulls: int = 100,
    common_end: bool = True,
    columns: list[str] | None = None,
    fill: str | None = "forward",
) -> pl.DataFrame:
    """Many households of one block as ``unique_id, ds, y`` (plus ``columns``), the panel used by multi-series chapters.

    Households are kept if they have fewer than ``max_nulls`` missing readings and, when ``common_end`` is true,
    their series ends on the last day of the data. The second rule gives every household the same test day under
    the ``block7-h48`` protocol (8 of the 50 block 7 households stop reporting earlier). With the defaults this
    returns 34 households. ``fill="forward"`` forward-fills gaps per household, ``fill=None`` keeps the nulls.
    """
    cols = ["unique_id", "ds", "y"] + [c for c in (columns or []) if c not in ("unique_id", "ds", "y")]
    lf = pl.scan_parquet(config.PROCESSED_FILE).filter(pl.col("file") == block).select(cols)
    stats = lf.group_by("unique_id").agg(nulls=pl.col("y").is_null().sum(), end=pl.col("ds").max())
    keep = stats.filter(pl.col("nulls") < max_nulls)
    if common_end:
        keep = keep.filter(pl.col("end") == pl.col("end").max())
    df = lf.join(keep.select("unique_id"), on="unique_id", how="inner").sort("unique_id", "ds").collect()
    if fill == "forward":
        df = df.with_columns(pl.col("y").forward_fill().over("unique_id"))
    elif fill is not None:
        raise ValueError(f"Unsupported fill: {fill!r}")
    return df
