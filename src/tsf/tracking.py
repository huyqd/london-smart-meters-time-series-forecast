"""MLflow helpers: log every model run so models and iterations can be compared.

Conventions
-----------
* One MLflow **experiment per protocol** (``london-<protocol>``). Runs in the same
  experiment share the data split, horizon and metrics, so they can be ranked together.
* Tags: ``chapter``, ``family``, ``model``, ``iteration``, ``protocol``, ``git_sha``.
* Re-rendering a chapter logs new runs; ``latest_runs`` keeps the newest run per
  (protocol, chapter, model, iteration).
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import polars as pl

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402

from tsf import config  # noqa: E402

for _name in ("mlflow", "alembic"):
    logging.getLogger(_name).setLevel(logging.WARNING)

# TSF_MLFLOW_DIR redirects tracking to another folder holding mlflow.db and mlruns/ (for example a scratch copy
# used to test a chapter without writing to the project database). Default: the project root.
_MLFLOW_DIR = Path(os.environ["TSF_MLFLOW_DIR"]).resolve() if os.environ.get("TSF_MLFLOW_DIR") else config.PROJECT_ROOT
TRACKING_URI = f"sqlite:///{_MLFLOW_DIR / 'mlflow.db'}"
ARTIFACT_ROOT = _MLFLOW_DIR / "mlruns"
EXPERIMENT_PREFIX = "london-"

FAMILIES = (
    "baseline", "ets", "arima", "regression", "theta", "mstl", "prophet", "tbats",
    "ml-linear", "ml-tree", "ml-boosting", "ensemble", "probabilistic", "conformal", "bayesian",
    "deep-learning", "foundation",
)


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=config.PROJECT_ROOT, capture_output=True, text=True
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def setup(protocol: str) -> str:
    """Point MLflow at the project database and select the experiment for ``protocol``."""
    if protocol not in config.PROTOCOLS:
        raise KeyError(f"Unknown protocol {protocol!r}; choose from {list(config.PROTOCOLS)}")
    mlflow.set_tracking_uri(TRACKING_URI)
    name = f"{EXPERIMENT_PREFIX}{protocol}"
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(ARTIFACT_ROOT / protocol).as_uri())
    mlflow.set_experiment(name)
    return name


def _flatten(params: dict[str, Any], prefix: str = "") -> dict[str, str]:
    flat: dict[str, str] = {}
    for key, value in params.items():
        full = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{full}."))
        else:
            flat[full] = str(value)[:500]
    return flat


def forecast_frame(cv: pl.DataFrame, model: str) -> pl.DataFrame:
    """Standard artifact shape for one model: ``unique_id, ds, cutoff, y, y_hat`` plus intervals.

    Renames ``{model}`` to ``y_hat`` and ``{model}-lo-80`` to ``y_hat-lo-80`` (and so on), so the
    comparison chapter can overlay forecasts from any model without knowing its column name.
    """
    keep = ["unique_id", "ds", "cutoff", "y", model] + [
        c for c in cv.columns if c.startswith(f"{model}-lo-") or c.startswith(f"{model}-hi-")
    ]
    return cv.select(keep).rename({c: c.replace(model, "y_hat", 1) for c in keep if c.startswith(model)})


def log_forecast_run(
    *,
    protocol: str,
    chapter: str,
    model: str,
    family: str,
    iteration: str,
    metrics: dict[str, float],
    params: dict[str, Any] | None = None,
    fit_seconds: float | None = None,
    forecasts: pl.DataFrame | None = None,
) -> str:
    """Log one model run and return its MLflow run id.

    Args:
        protocol: key of ``config.PROTOCOLS``; selects the experiment.
        chapter: chapter slug, for example ``"05-arima"``.
        model: display name, for example ``"AutoARIMA"``.
        family: one of ``FAMILIES``.
        iteration: short slug for the variant, for example ``"v2-fourier-k10"``. Use a numeric
            prefix (v1, v2, ...) so iterations sort in the order they were tried.
        metrics: from ``tsf.evaluation.metrics_dict``.
        params: hyperparameters, features and exogenous columns used.
        fit_seconds: wall-clock time for fitting and forecasting.
        forecasts: forecast frame stored as the ``forecasts.parquet`` artifact.
    """
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family!r}; choose from {FAMILIES}")
    setup(protocol)
    all_metrics = dict(metrics)
    if fit_seconds is not None:
        all_metrics["fit_seconds"] = float(fit_seconds)
    with mlflow.start_run(run_name=f"{chapter}/{model}/{iteration}") as run:
        mlflow.set_tags(
            {
                "chapter": chapter,
                "family": family,
                "model": model,
                "iteration": iteration,
                "protocol": protocol,
                "git_sha": _git_sha(),
            }
        )
        if params:
            mlflow.log_params(_flatten(params))
        mlflow.log_metrics({k: float(v) for k, v in all_metrics.items() if v is not None})
        if forecasts is not None:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "forecasts.parquet"
                forecasts.write_parquet(path)
                mlflow.log_artifact(str(path))
        return run.info.run_id


def latest_runs(protocol: str | None = None, chapter: str | None = None) -> pl.DataFrame:
    """Newest run per (protocol, chapter, model, iteration), one flat row per run.

    Columns: protocol, chapter, family, model, iteration, run_id, start_time, git_sha, then one
    column per metric (mae, rmse, mase, ..., fit_seconds).
    """
    mlflow.set_tracking_uri(TRACKING_URI)
    names = (
        [f"{EXPERIMENT_PREFIX}{protocol}"]
        if protocol
        else [e.name for e in mlflow.search_experiments() if e.name.startswith(EXPERIMENT_PREFIX)]
    )
    names = [n for n in names if mlflow.get_experiment_by_name(n) is not None]
    if not names:
        return pl.DataFrame()
    runs = mlflow.search_runs(experiment_names=names, output_format="pandas")
    if runs.empty:
        return pl.DataFrame()
    tag_cols = ["protocol", "chapter", "family", "model", "iteration", "git_sha"]
    out = {c: runs[f"tags.{c}"] for c in tag_cols if f"tags.{c}" in runs}
    out["run_id"] = runs["run_id"]
    out["start_time"] = runs["start_time"]
    for col in runs.columns:
        if col.startswith("metrics."):
            out[col.removeprefix("metrics.")] = runs[col]
    df = pl.from_pandas(__import__("pandas").DataFrame(out)).drop_nulls("model")
    if chapter:
        df = df.filter(pl.col("chapter") == chapter)
    return (
        df.sort("start_time")
        .unique(["protocol", "chapter", "model", "iteration"], keep="last", maintain_order=True)
        .sort("protocol", "chapter", "iteration", "model")
    )


def load_forecasts(run_id: str) -> pl.DataFrame:
    """Read back the ``forecasts.parquet`` artifact of a run."""
    mlflow.set_tracking_uri(TRACKING_URI)
    path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="forecasts.parquet")
    return pl.read_parquet(path)
