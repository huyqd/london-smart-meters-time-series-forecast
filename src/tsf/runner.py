"""Fit, time, score and log several model variants under one protocol.

Chapters describe their variants as a list of ``Variant`` objects and call
``run_statsforecast`` once per protocol. Failures (for example a multiplicative
model on data with zeros) are collected, not raised, so a chapter can show them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import polars as pl
from statsforecast import StatsForecast

from tsf import config, tracking
from tsf.evaluation import metrics_dict, score


@dataclass
class Variant:
    """One model variant: an estimator plus how to label it in MLflow."""

    column: str  # unique column name in the CV frame (the estimator's alias)
    estimator: Any
    model: str  # MLflow ``model`` tag, shared by iterations of the same model
    iteration: str  # MLflow ``iteration`` tag, for example "v2-holt"
    params: dict[str, Any] = field(default_factory=dict)
    input_size: int | None = None  # train each window on at most this many latest observations


@dataclass
class RunResult:
    cv: pl.DataFrame
    scores: pl.DataFrame
    seconds: dict[str, float]
    failures: dict[str, str]


def run_statsforecast(
    series: pl.DataFrame,
    variants: list[Variant],
    *,
    protocol: str,
    chapter: str,
    family: str,
    log: bool = True,
) -> RunResult:
    """Cross-validate each variant on its own, score all together and log each to MLflow."""
    cfg = config.PROTOCOLS[protocol]
    frames: dict[str, pl.DataFrame] = {}
    seconds: dict[str, float] = {}
    failures: dict[str, str] = {}
    for v in variants:
        start = time.perf_counter()
        try:
            frames[v.column] = StatsForecast(models=[v.estimator], freq=config.FREQ).cross_validation(
                df=series,
                h=cfg["h"],
                n_windows=cfg["n_windows"],
                step_size=cfg["step_size"],
                level=config.LEVELS,
                input_size=v.input_size,
            )
        except Exception as exc:  # collected so the chapter can explain it
            failures[v.column] = f"{type(exc).__name__}: {exc}"
            continue
        seconds[v.column] = time.perf_counter() - start

    ok = [v for v in variants if v.column in frames]
    if not ok:
        raise RuntimeError(f"All variants failed: {failures}")
    cv = frames[ok[0].column]
    for v in ok[1:]:
        cv = cv.join(frames[v.column].drop("y"), on=["unique_id", "ds", "cutoff"])
    scores = score(cv, [v.column for v in ok], series, levels=config.LEVELS)
    if log:
        for v in ok:
            tracking.log_forecast_run(
                protocol=protocol,
                chapter=chapter,
                model=v.model,
                family=family,
                iteration=v.iteration,
                metrics=metrics_dict(scores, v.column),
                params=v.params,
                fit_seconds=seconds[v.column],
                forecasts=tracking.forecast_frame(cv, v.column),
            )
    return RunResult(cv=cv, scores=scores, seconds=seconds, failures=failures)
