# Applied Time Series Forecasting

A Quarto book and hands-on manual for learning applied time series forecasting, built on half-hourly electricity
use from the London smart meter dataset. It goes from baselines through statistical models, machine learning,
probabilistic forecasting and deep learning. Every model is explained (intuition, math, assumptions) and fitted on
the same data with the same evaluation setup, and every run is logged to MLflow so models and iterations can be
compared across chapters.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and [Quarto](https://quarto.org/) (1.10 or later).

```bash
uv sync                                     # Python 3.14 environment, including torch and neuralforecast
uv run python -m ipykernel install --user --name london-tsf --display-name "london-tsf (uv)"
uv run python scripts/download_data.py      # raw Kaggle data (needs ~/.kaggle/kaggle.json), 9.6 GB unzipped
uv run python scripts/prepare_data.py       # processed parquet, about 4 s
```

## Render

```bash
uv run quarto render                        # whole book into _book/
uv run quarto render chapters/05-arima.qmd  # one chapter
```

- `freeze: auto` re-executes a chapter only when its source changes; `_freeze/` is committed, so the book renders
  without the data or long runs.
- Render chapters **in order** after changing results: later chapters read earlier chapters' runs from MLflow
  (for example the ensembles chapter combines chapters 03 to 12, the global chapters compare with chapter 15).
- A chapter fails loudly instead of printing a wrong sentence: directional claims are computed in code or guarded
  by `assert`.

## Results in MLflow

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

- One experiment per **protocol**: `single-h48` (one household, last day), `single-h48-cv10` (the same household,
  10 daily windows; use this one for decisions), `block7-h48` (34 households of block 7, last day).
- Every run is tagged with `chapter`, `family`, `model` and `iteration` (`v1-...`, `v2-...` in the order tried) and
  stores its forecasts as `forecasts.parquet`.
- To run chapter code without touching the project store, make a private copy:
  `uv run python scripts/scratch_mlflow.py /tmp/x/ml && export TSF_MLFLOW_DIR=/tmp/x/ml`.

## Layout

```
_quarto.yml, index.qmd       book configuration and preface
chapters/NN-*.qmd            chapters 00 to 24 (file NN renders as Chapter NN)
appendix/                    A forecast scoring, B conformal prediction, C conformal under shift, glossary
src/tsf/                     shared package: config, data, evaluation, tracking, runner, cvrun, plotting
scripts/                     download_data.py, prepare_data.py, scratch_mlflow.py
plans/                       migration plan, agent briefs and per-chapter review notes
AGENTS.md                    writing and code rules for the book
```

## Chapters, and the notebooks they replace

| Part | Chapter | Replaces | Render time (s) |
|---|---|---|---:|
| Foundations | 00 Data and evaluation setup | 0.data-retrieval | 15 |
| | 01 Exploratory data analysis | 1.time-series-eda | 14 |
| | 02 Decomposition | 2.time-series-decomposition and -fixed | 30 |
| Statistical models | 03 Baselines and metrics | 3.time-series-baseline-forecast | 19 |
| | 04 Exponential smoothing | 4.time-series-exponential-smoothing | 215 |
| | 05 ARIMA and SARIMA | 5.time-series-arima | 1175 |
| | 06 Regression and dynamic regression | 6.time-series-regression | 156 |
| | 07 Theta, MSTL, TBATS, Prophet | 7.time-series-statistical-models | 157 |
| | 08 Forecastability | 7.5.time-series-forecastability | 48 |
| Machine learning | 09 Feature engineering | 8.time-series-feature-engineering | 21 |
| | 10 Target transforms | 9.time-series-target-transform | 75 |
| | 11 Machine learning models | 10.time-series-ml | 71 |
| | 12 Multi-step strategies | 11.time-series-ml-strategy | 88 |
| | 13 Ensembles | 12.time-series-ensemble | 23 |
| Many series | 14 Missing data | 13.time-series-handle-mising-data | 39 |
| | 15 Local forecasting | 14.time-series-local-forecast | 55 |
| | 16 Global vs local | 15.time-series-glocal-forecast | 26 |
| Probabilistic | 17 Probabilistic intervals | 16.1.time-series-probabilistic-forecast | 172 |
| | 18 Conformal prediction | 16.2.time-series-probabilistic-forecast | 167 |
| | 19 Bayesian forecasting | 16.3.time-series-probabilistic-forecast | 105 |
| Deep learning | 20 Neural networks (MLP, N-BEATS, N-HiTS) | 17.time-series-deep-learning | 327 |
| | 21 Recurrent networks | 18.time-series-deep-learning | 127 |
| | 22 Attention | 19.time-series-deep-learning-attention | 250 |
| | 23 Global deep learning | 20.time-series-global-deep-learning | 207 |
| | 24 Probabilistic deep learning | 21.time-series-probabilistic-deep-learning | 134 |
| Appendices | A Forecast scoring, B Conformal prediction, C Conformal under shift | supplements/ | 17 to 21 each |

Render times are from one sequential render on a 14-core laptop (CPU only). The old notebooks are in git history.

## Library issues found while writing the book

Each is reproduced on a toy example in the chapter that relies on it.

- `mlforecast` 1.1.0: with `max_horizon` and `date_features`, each step model is trained on the calendar of the
  first step but predicts with the calendar of its own step (chapter 12, with a workaround).
- `statsforecast` 2.1.1: `Theta` silently switches multiplicative to additive and `TBATS(use_boxcox=True)`
  disables Box-Cox when the data has zeros (chapter 07); `cross_validation_fitted_values()` fails on polars input
  (chapter 17); `AutoETS(model="AAA")` may return a damped model unless `damped=False` (chapter 04).
- `neuralforecast` 3.4: `cross_validation(refit=True)` continues from the previous window's weights (chapter 20);
  TFT repeats the last value as future inputs when `futr_exog_list` is not given (chapter 22).
- Kaggle data: 8 of the 25 bank holiday dates have day and month swapped (corrected in `tsf.data`, chapter 00).
