"""Engine-agnostic runner: time, score and log variants that bring their own cross-validation function.

``tsf.runner.run_statsforecast`` fits every variant on the same series with StatsForecast. Some chapters need
a different feature frame per variant (regression with different regressors) or a different engine
(MLForecast). Here each variant supplies ``cross_validate(cfg) -> pl.DataFrame`` and this module does the rest.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import polars as pl

from tsf import config, tracking
from tsf.evaluation import metrics_dict, score


@dataclass
class CVVariant:
    column: str  # name of the prediction column returned by ``cross_validate``
    model: str  # MLflow ``model`` tag
    iteration: str  # MLflow ``iteration`` tag, for example "v3-fourier-d10-w5"
    cross_validate: Callable[[dict[str, Any]], pl.DataFrame]  # takes config.PROTOCOLS[protocol]
    params: dict[str, Any] = field(default_factory=dict)
    intervals: bool = False  # True if the frame has ``{column}-lo-{level}`` / ``-hi-`` columns


@dataclass
class CVResult:
    cv: pl.DataFrame  # all variants joined on (unique_id, ds, cutoff)
    scores: pl.DataFrame
    seconds: dict[str, float]
    failures: dict[str, str]


def run_variants(
    series: pl.DataFrame,
    variants: list[CVVariant],
    *,
    protocol: str,
    chapter: str,
    family: str,
    log: bool = True,
) -> CVResult:
    """Run every variant under one protocol, score against ``series`` and log to MLflow."""
    cfg = config.PROTOCOLS[protocol]
    frames: dict[str, pl.DataFrame] = {}
    seconds: dict[str, float] = {}
    failures: dict[str, str] = {}
    for v in variants:
        start = time.perf_counter()
        try:
            frames[v.column] = v.cross_validate(cfg)
        except Exception as exc:  # collected so the chapter can explain it
            failures[v.column] = f"{type(exc).__name__}: {exc}"
            continue
        seconds[v.column] = time.perf_counter() - start

    ok = [v for v in variants if v.column in frames]
    if not ok:
        raise RuntimeError(f"All variants failed: {failures}")

    score_parts = []
    for v in ok:
        score_parts.append(
            score(frames[v.column], [v.column], series, levels=config.LEVELS if v.intervals else None)
        )
    scores = pl.concat(score_parts)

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
                forecasts=tracking.forecast_frame(frames[v.column], v.column),
            )

    keys = ["unique_id", "ds", "cutoff"]
    cv = frames[ok[0].column]
    for v in ok[1:]:
        cv = cv.join(frames[v.column].select(keys + [c for c in frames[v.column].columns if c.startswith(v.column)]), on=keys)
    return CVResult(cv=cv, scores=scores, seconds=seconds, failures=failures)
