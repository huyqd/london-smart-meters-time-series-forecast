"""One place to score forecasts, so every chapter reports the same metrics."""

from __future__ import annotations

from functools import partial
from typing import Sequence

import polars as pl
from utilsforecast.evaluation import evaluate
from utilsforecast.losses import coverage, mae, mase, rmse, smape, winkler_score

from tsf import config

POINT_METRICS = ("mae", "rmse", "mase", "smape")


def score(
    cv_df: pl.DataFrame,
    models: Sequence[str],
    train_df: pl.DataFrame,
    levels: Sequence[int] | None = None,
    season_length: int = config.SEASON_LENGTH,
) -> pl.DataFrame:
    """Score cross-validation forecasts.

    Args:
        cv_df: output of ``cross_validation`` (``unique_id, ds, cutoff, y`` and one column per model,
            plus ``{model}-lo-{level}`` / ``{model}-hi-{level}`` when ``levels`` is given).
        models: model columns to score.
        train_df: the full series (``unique_id, ds, y``). It is used for the MASE scale, which is
            computed on the data before each cutoff.
        levels: prediction interval levels to score (coverage and Winkler score).
        season_length: seasonal period used for the MASE scale (48 = one day).

    Returns:
        Long frame ``model, metric, value``, averaged over series and cutoffs.
        Metrics: mae, rmse, mase, smape, and ``coverage_{l}`` and ``winkler_{l}`` for each level.
    """
    models = list(models)
    point = evaluate(
        cv_df,
        metrics=[mae, rmse, partial(mase, seasonality=season_length), smape],
        models=models,
        train_df=train_df,
    )
    frames = [point]
    if levels:
        frames.append(
            evaluate(cv_df, metrics=[coverage, winkler_score], models=models, level=list(levels))
            .with_columns(
                pl.col("metric")
                .str.replace("winkler_score_level", "winkler_")
                .str.replace("coverage_level", "coverage_")
            )
        )
    long = pl.concat(frames).unpivot(
        on=models, index=["unique_id", "cutoff", "metric"], variable_name="model", value_name="value"
    )
    return (
        long.group_by("model", "metric", maintain_order=True)
        .agg(pl.col("value").mean())
        .sort("model")
    )


def score_wide(scores: pl.DataFrame) -> pl.DataFrame:
    """Pivot ``score`` output to one row per model, ordered by MAE."""
    wide = scores.pivot(on="metric", index="model", values="value")
    return wide.sort("mae") if "mae" in wide.columns else wide


def metrics_dict(scores: pl.DataFrame, model: str) -> dict[str, float]:
    """The metrics of one model as a plain dict, ready for MLflow."""
    rows = scores.filter(pl.col("model") == model)
    return dict(zip(rows["metric"].to_list(), rows["value"].to_list()))
