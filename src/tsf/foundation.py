"""Zero-shot cross-validation for pretrained (foundation) models.

Foundation models are not fitted: for every cross-validation cutoff they read the context (the series before the
cutoff) and output quantiles. ``zero_shot_cv`` does the bookkeeping the same way for every model, so the result has
the book's cross-validation layout and can go straight into ``tsf.evaluation.score`` and ``tsf.cvrun.run_variants``:

    unique_id, ds, cutoff, y, <model>, <model>-lo-80, <model>-hi-80, <model>-lo-95, <model>-hi-95

The point forecast is the median (it minimises MAE), and the interval at level L uses the quantiles
(1 - L/100)/2 and 1 - (1 - L/100)/2. Cutoffs are the same as ``statsforecast``/``mlforecast`` cross-validation for the
protocol, so results line up window by window with every other chapter.
"""

from __future__ import annotations

import time
from typing import Callable, Sequence

import numpy as np
import polars as pl

from tsf import config

# predict(context, future, quantiles) -> array (n_series, len(quantiles), h), series in context["unique_id"] order
#   context: polars frame, one block of rows per series (sorted by unique_id, ds), the last `context_length` rows before
#            the cutoff, with every column of `series` (y and any covariates)
#   future:  polars frame with the next h rows per series (same order), all columns except y (known-future covariates)
Predictor = Callable[[pl.DataFrame, pl.DataFrame, list[float]], np.ndarray]


def quantile_levels(levels: Sequence[int] = config.LEVELS) -> list[float]:
    """Median plus the two quantiles of each interval level, sorted (for 80 and 95: 0.025, 0.1, 0.5, 0.9, 0.975)."""
    qs = {0.5}
    for lv in levels:
        a = (1 - lv / 100) / 2
        qs |= {round(a, 6), round(1 - a, 6)}
    return sorted(qs)


def cutoffs_for(series: pl.DataFrame, protocol: str) -> list:
    """The cross-validation cutoffs of a protocol: the last timestamp of each training window (all series share them)."""
    cfg = config.PROTOCOLS[protocol]
    ds = series.filter(pl.col("unique_id") == series["unique_id"][0])["ds"].sort()
    n = len(ds)
    return [ds[n - cfg["h"] - (cfg["n_windows"] - 1 - k) * cfg["step_size"] - 1] for k in range(cfg["n_windows"])]


def zero_shot_cv(
    series: pl.DataFrame,
    predict: Predictor,
    *,
    protocol: str,
    model: str,
    context_length: int,
    levels: Sequence[int] = config.LEVELS,
) -> tuple[pl.DataFrame, float]:
    """Run a pretrained model over the protocol's cutoffs. Returns (cross-validation frame, seconds spent in predict).

    ``series`` holds ``unique_id, ds, y`` and optionally covariate columns; every series must end on the same day
    (``tsf.data.load_series`` or ``tsf.data.load_panel``).
    """
    h = config.PROTOCOLS[protocol]["h"]
    qs = quantile_levels(levels)
    series = series.sort("unique_id", "ds")
    ids = series["unique_id"].unique(maintain_order=True).to_list()
    frames, seconds = [], 0.0
    for cutoff in cutoffs_for(series, protocol):
        past = series.filter(pl.col("ds") <= cutoff)
        context = past.group_by("unique_id", maintain_order=True).tail(context_length).sort("unique_id", "ds")
        target = series.filter(pl.col("ds") > cutoff).group_by("unique_id", maintain_order=True).head(h).sort("unique_id", "ds")
        future = target.drop("y")
        start = time.perf_counter()
        out = np.asarray(predict(context, future, qs), dtype=float)
        seconds += time.perf_counter() - start
        if out.shape != (len(ids), len(qs), h):
            raise ValueError(f"predict returned shape {out.shape}, expected {(len(ids), len(qs), h)}")
        cols = {model: out[:, qs.index(0.5), :].ravel()}
        for lv in levels:
            a = round((1 - lv / 100) / 2, 6)
            cols[f"{model}-lo-{lv}"] = out[:, qs.index(a), :].ravel()
            cols[f"{model}-hi-{lv}"] = out[:, qs.index(round(1 - a, 6)), :].ravel()
        frames.append(
            target.select("unique_id", "ds", "y")
            .with_columns(pl.lit(cutoff).alias("cutoff"), *[pl.Series(k, v) for k, v in cols.items()])
            .select("unique_id", "ds", "cutoff", "y", *cols)
        )
    return pl.concat(frames), seconds
