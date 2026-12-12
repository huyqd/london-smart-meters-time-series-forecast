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


def window_mae(frame: pl.DataFrame, column: str = "y_hat") -> pl.DataFrame:
    """MAE per cross-validation window (``cutoff``), averaged over series: ``cutoff, mae``.

    ``frame`` is a cross-validation frame or a logged ``forecasts.parquet`` (``tracking.load_forecasts``), with
    ``unique_id, ds, cutoff, y`` and the prediction in ``column``.
    """
    return (
        frame.with_columns((pl.col("y") - pl.col(column)).abs().alias("_ae"))
        .group_by("cutoff", "unique_id")
        .agg(pl.col("_ae").mean())
        .group_by("cutoff")
        .agg(mae=pl.col("_ae").mean())
        .sort("cutoff")
    )


def paired_compare(a: pl.DataFrame, b: pl.DataFrame, a_col: str = "y_hat", b_col: str = "y_hat", by: str = "cutoff") -> dict:
    """Paired comparison of two forecasts scored on the same windows (``by="cutoff"``) or series (``by="unique_id"``).

    Returns the mean of ``MAE_a - MAE_b`` over the units, its standard error (``std / sqrt(n)``, ddof 1), ``t`` (mean
    over standard error), how many units favour ``a``, ``n``, and a ``verdict``: ``"a better"`` or ``"b better"`` when
    ``|t| >= 2``, otherwise ``"not distinguishable"``. Negative ``mean_diff`` means ``a`` has the lower error.
    """
    import math

    def per_unit(f, col):
        return (
            f.with_columns((pl.col("y") - pl.col(col)).abs().alias("_ae"))
            .group_by(by, "unique_id" if by == "cutoff" else "cutoff")
            .agg(pl.col("_ae").mean())
            .group_by(by)
            .agg(mae=pl.col("_ae").mean())
        )

    j = per_unit(a, a_col).join(per_unit(b, b_col), on=by, suffix="_b")
    if j.is_empty():
        raise ValueError("No common windows or series between the two forecasts.")
    d = (j["mae"] - j["mae_b"]).to_numpy()
    n = len(d)
    mean = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    t = mean / se if se and se > 0 else float("nan")
    verdict = "not distinguishable" if not (abs(t) >= 2) else ("a better" if mean < 0 else "b better")
    return dict(mean_diff=mean, se=se, t=t, a_wins=int((d < 0).sum()), n=n, verdict=verdict)


def score_by_series(cv_df: pl.DataFrame, models: Sequence[str], train_df: pl.DataFrame, season_length: int = config.SEASON_LENGTH) -> pl.DataFrame:
    """Point metrics per series (averaged over windows): ``unique_id, model, mae, rmse, mase, smape``.

    ``score`` averages over series; use this for per-household analysis in multi-series chapters.
    """
    models = list(models)
    res = evaluate(
        cv_df,
        metrics=[mae, rmse, partial(mase, seasonality=season_length), smape],
        models=models,
        train_df=train_df,
    )
    long = res.unpivot(on=models, index=["unique_id", "cutoff", "metric"], variable_name="model", value_name="value")
    return (
        long.group_by("unique_id", "model", "metric")
        .agg(pl.col("value").mean())
        .pivot(on="metric", index=["unique_id", "model"], values="value")
        .sort("unique_id", "model")
    )
