# Plan: uv environment, Quarto book migration, MLflow model comparison

Handoff document. It is written so another agent can execute it without the original conversation. Read it fully before starting.

## 0. Goal and scope

Turn this repository of Jupyter notebooks into a **Quarto book** that works as a manual for learning applied time series forecasting:

1. A reproducible **uv** environment.
2. Every notebook migrated to **`.qmd`** and **re-executed from scratch** (no outputs carried over from `.ipynb`).
3. Each model chapter explains the model in depth (intuition, math, assumptions, diagnostics).
4. Every model run is logged to **MLflow** so metrics can be compared across models and across iterations of the same model, in a dedicated comparison chapter.

### Decisions already made by the owner

| Topic | Decision |
|---|---|
| Data | Download it (Kaggle credentials exist at `~/.kaggle/kaggle.json`; never print or commit them). |
| Outputs | Re-run everything. No `.ipynb` outputs are kept. |
| Scope of this handoff | Chapters **0 to 16.3** plus `supplements/`. **Stop before 17 to 21** (deep learning) and hand back for review. |
| Quarto project type | `book`. |
| Experiment tracking | **MLflow** (local, file and SQLite based). |

### Out of scope for this handoff

- Notebooks `17`, `18`, `19`, `20`, `21`. Leave the `.ipynb` files untouched. Do not install the `dl` dependency group unless a chapter in scope needs `torch` (see section 3).
- Publishing (GitHub Pages). Only local rendering.
- Commits are fine on a feature branch (`quarto-migration`). Do not push, and do not commit to `master`.

### Reference implementation

`/Users/h33662/Projects/takehome-assignments/flexa/` is a working Quarto project by the same owner. Copy its conventions:

- `_quarto.yml` (cosmo theme, `code-fold`, `code-tools`, `toc`, `number-sections`, `freeze: auto`, `jupyter: python3`).
- `AGENTS.md` (writing rules: bullets, finding then number then implication, no em dashes, no hard-coded numbers in text, chunk labels and captions, plotly figures, `to_markdown()` tables).
- A shared helper module imported by every chapter (`flexa_data.py`, `plotting.py`).
- The `N = {}` pattern plus inline expressions `` `{python} N['x']` `` to quote computed numbers in prose. Chapters that do this need `execute: cache: false` in their front matter (Jupyter cache does not allow inline expressions).

## 1. Current state (verified 2026-12-09)

### Files

```
0.data-retrieval.ipynb ... 21.time-series-probabilistic-deep-learning.ipynb   (26 numbered notebooks)
supplements/{conformal-prediction, conformal-prediction-under-distribution-shift, forecast-scoring}.ipynb
metrics_utils.py      winkler_score() for polars frames
plotting_utils.py     plot_acf/pacf, plot_series_acf_pacf, plot_residuals_diagnostic, plotly_series,
                      plot_decomposition, plot_ets_components, plot_data_availability_heatmap, ...
summary_utils.py      print_ets_fitted_summary, print_arima_fitted_summary, regression summaries, get_fitted_residuals
pyproject.toml, uv.lock   DANGLING symlinks to ../../tutorials/ (target no longer exists)
.vscode/launch.json
```

### Known problems

- **No working environment.** `pyproject.toml` and `uv.lock` point to a missing directory.
- **The preprocessed dataset is not produced by anything in the repo.** Every notebook reads
  `data/london_smart_meters/preprocessed/london_smart_meters_merged_block_0-7.parquet`.
  `0.data-retrieval.ipynb` only downloads the raw Kaggle dataset. The preprocessing came from an external source (the format matches the "Modern Time Series Forecasting with Python" book pipeline). It must be **rebuilt** (section 4).
- **Boilerplate is duplicated in every notebook:** the read_parquet, datetime_range, explode, filter to `block_7` and `MAC000193`, and forward-fill sequence.
- **The evaluation setup is mostly shared, but hard-coded per notebook:** `MAC000193`, `block_7`, `freq="30m"`, `h=48`, `n_windows=1`, but `step_size` is 1 in some notebooks and 48 in others. Notebooks 13, 14 and 15 use several series.
- **Metrics only live in notebook output.** There is no way to compare across notebooks.
- **Duplicates:** `2.time-series-decomposition.ipynb` and `2.time-series-decomposition-fixed.ipynb`. The `-fixed` version is the structured one.
- **No prose:** `0`, `1`, `7.5` and `12` have no markdown cells. `9` has only 2.
- **Huge outputs:** `1` (14 MB), `2-fixed` (49 MB), `10` (18 MB) and `13` (9 MB). The cause is embedded plotly figures of full-resolution series.
- **README** stage table numbering does not match the notebooks.
- `.gitignore` is the large GitHub Python template. It already ignores `data` (line 177).

### Imports used (from a scan of all notebooks)

`utilsforecast, plotly, mlforecast, sklearn, statsforecast, polars, numpy, jax, neuralforecast, torch, matplotlib, statsmodels, pandas, seaborn, shap, xgboost, sktime, scipy, lightgbm, tsfeatures, prophet, kaggle` plus the three local utils.

Per-notebook imports of `torch`, `neuralforecast` and `jax` must be checked before deciding the dependency groups (16.3 is Bayesian and may use jax/numpyro).

## 2. Target layout

```
.
├── _quarto.yml
├── index.qmd                     # landing page and learning path (replaces README table)
├── AGENTS.md                     # writing and code rules for this book (adapted from flexa)
├── README.md                     # short: setup, data, render, mlflow ui
├── pyproject.toml / uv.lock / .python-version
├── src/tsf/                      # shared package, installed editable
│   ├── __init__.py
│   ├── config.py                 # paths, protocol constants
│   ├── data.py                   # load_long(), load_series(), prepare raw -> processed
│   ├── evaluation.py             # cv wrapper, metric computation in one place
│   ├── tracking.py               # MLflow helpers
│   ├── metrics.py                # (was metrics_utils.py) winkler, coverage, crps helpers
│   ├── plotting.py               # (was plotting_utils.py)
│   └── summaries.py              # (was summary_utils.py)
├── scripts/
│   ├── download_data.py          # Kaggle download (replaces logic from notebook 0)
│   └── prepare_data.py           # raw -> processed parquet
├── chapters/
│   ├── 00-data.qmd
│   ├── 01-eda.qmd
│   ├── 02-decomposition.qmd
│   ├── 03-baselines.qmd
│   ├── 04-exponential-smoothing.qmd
│   ├── 05-arima.qmd
│   ├── 06-regression.qmd
│   ├── 07-statistical-models.qmd
│   ├── 08-forecastability.qmd            # was 7.5
│   ├── 09-feature-engineering.qmd        # was 8
│   ├── 10-target-transforms.qmd          # was 9
│   ├── 11-machine-learning.qmd           # was 10
│   ├── 12-ml-strategies.qmd              # was 11
│   ├── 13-ensembles.qmd                  # was 12
│   ├── 14-missing-data.qmd               # was 13
│   ├── 15-local-forecasting.qmd          # was 14
│   ├── 16-global-vs-local.qmd            # was 15
│   ├── 17-probabilistic-intervals.qmd    # was 16.1
│   ├── 18-conformal-prediction.qmd       # was 16.2
│   ├── 19-bayesian-forecasting.qmd       # was 16.3
│   └── 99-model-comparison.qmd           # NEW, reads MLflow
├── appendix/
│   ├── a-forecast-scoring.qmd
│   ├── b-conformal-prediction.qmd
│   ├── c-conformal-under-shift.qmd
│   └── glossary.qmd
├── plans/                        # this file
├── data/                         # gitignored
└── mlruns/, mlflow.db            # gitignored
```

The renumbering removes decimal numbers. The deep learning chapters will later become `20-...` to `24-...`. Keep a mapping table (old file to new file) in `README.md` so the owner can find their old notebooks.

Remove the old `.ipynb` file in the same commit that adds its working `.qmd` replacement (git history keeps the original). **Do not delete 17 to 21.**

## 3. Phase 1: Environment with uv

1. Create the branch: `git switch -c quarto-migration`.
2. Remove the dangling symlinks: `rm pyproject.toml uv.lock` (they are symlinks; check with `ls -l` first).
3. Initialise:
   ```bash
   uv init --bare --python 3.14 --name london-smart-meters-tsf
   echo "3.14" > .python-version
   ```
   **DONE (2026-12-09): Python 3.14**, the latest. All packages in the main group resolve and import on it (verified). Use `requires-python = ">=3.12"`.
4. Configure `pyproject.toml` so `src/tsf` is an installable package (hatchling build backend, `packages = ["src/tsf"]`). Then `uv sync` installs it in editable mode.
5. Add dependencies:
   ```bash
   uv add polars pandas"<3" numpy scipy pyarrow \
          statsforecast mlforecast utilsforecast tsfeatures \
          scikit-learn xgboost lightgbm shap statsmodels sktime prophet \
          plotly matplotlib seaborn tabulate \
          mlflow kaggle \
          jupyter jupyter-cache ipykernel
   uv add --group dev ruff nbstripout
   uv add --group dl torch neuralforecast      # needed only for 17-21; do not sync by default
   ```
   - If `jax` (or `numpyro`) is used in 16.3 or the supplements, add it to the main group. Otherwise put it in `dl`.
   - If a chapter in scope imports `torch` or `neuralforecast`, check what for and either rewrite that chunk or move the dependency to the main group. Record the decision in the README.
   - Do not pin exact versions by hand; `uv.lock` does that. Add upper bounds only when something breaks.
   - **Packages held back by other packages' caps (checked 2026-12-09):** `pandas` stays at 2.3.3 because `mlforecast 1.1.0` requires `pandas<3`. `scikit-learn` stays at 1.9.1 because `sktime 1.3.0` requires `<1.10` (PyPI has 1.10.0). sktime is used only in old notebooks 11 and 13 (`make_reduction`, `Imputer`, `StatsForecastAutoETS`). Re-check both caps with `uv lock --upgrade` before finishing, and drop sktime if replacing those few chunks is cheap.
6. Register the kernel so Quarto uses the project environment:
   ```bash
   uv run python -m ipykernel install --user --name london-tsf --display-name "london-tsf (uv)"
   ```
   and set `jupyter: london-tsf` in `_quarto.yml`. Alternative: always render through `uv run quarto render` with `jupyter: python3`. Pick one, test it, and document it in the README.
7. **Acceptance:** `uv run python -c "import statsforecast, mlforecast, mlflow, polars, prophet, sktime, tsfeatures, tsf"` succeeds.

## 4. Phase 2: Data

### 4.1 Download

**Already done during planning (2026-12-09):** the raw dataset was downloaded and unzipped to `data/london_smart_meters/raw/` (9.6 GB unzipped). Do not download it again. The layout is:

```
data/london_smart_meters/raw/
├── halfhourly_dataset/halfhourly_dataset/block_0.csv ... block_111.csv   # note the nested folder
│     columns: LCLid, tstp ("2011-12-08 14:00:00.0000000"), energy(kWh/hh) (string, padded with spaces, "Null" for missing)
├── informations_households.csv   LCLid, stdorToU, Acorn, Acorn_grouped, file
├── uk_bank_holidays.csv          "Bank holidays" (date), "Type" (name)
├── weather_hourly_darksky.csv    visibility, windBearing, temperature, time, dewPoint, pressure,
│                                 apparentTemperature, windSpeed, precipType, icon, humidity, summary
├── acorn_details.csv, daily_dataset/, daily_dataset.csv, hhblock_dataset/, weather_daily_darksky.csv
└── darksky_parameters_documentation.html
```

`scripts/download_data.py` (still write it, so others can rebuild the data):

- Uses the Kaggle API with `~/.kaggle/kaggle.json`. Dataset: `jeanmidev/smart-meters-in-london`. Target: `data/london_smart_meters/raw/`. Unzip. The equivalent CLI command is `kaggle datasets download -d jeanmidev/smart-meters-in-london -p data/london_smart_meters/raw --unzip`.
- Idempotent: skip if `halfhourly_dataset/halfhourly_dataset/block_0.csv` exists.
- The other datasets in notebook 0 (1C sales, Bixi, Turkish retail, Sunspot, Monash electricity, Dominick) are **not used** by any chapter. Do not download them. Mention them in `00-data.qmd` as optional, with the code shown but not executed (`#| eval: false`).

`data` is already ignored (`.gitignore` line 177).

### 4.2 Preprocess (rebuild the missing step)

`scripts/prepare_data.py` writes **long format** directly. That removes the datetime_range and explode boilerplate from every chapter:

`data/london_smart_meters/processed/blocks_0-7_long.parquet`, one row per (household, timestamp):

| column | source |
|---|---|
| `unique_id` | `LCLid` |
| `ds` | half-hourly timestamp (`tstp`), timezone-naive local time, 30-minute grid |
| `y` | `energy(kWh/hh)` cast to float (raw has strings such as `"Null"`) |
| `file` | block name, for example `block_7` |
| `Acorn`, `Acorn_grouped` | `informations_households.csv` |
| `holidays` | `uk_bank_holidays.csv`, holiday name or null, joined on date |
| `visibility, windBearing, temperature, dewPoint, pressure, apparentTemperature, windSpeed, precipType, icon, humidity, summary` | `weather_hourly_darksky.csv`, hourly, forward-filled to 30 minutes |

Rules:

- Blocks 0 to 7 only, which matches the old file name `block_0-7`.
- Reindex each household to a complete 30-minute grid from its first to its last timestamp. Missing readings stay **null**. Do not impute here: chapter 14 (missing data) and the forward-fill in the old notebooks rely on nulls.
- Deduplicate timestamps per household (the raw data has a few duplicates).
- Write with polars; use a lazy scan for the CSVs.

Also provide the old **compact** file (`.../preprocessed/london_smart_meters_merged_block_0-7.parquet` with `LCLid, start_timestamp, series_length, energy_consumption[list], file, ...`), only if needed to diff against old notebook outputs. It is not required otherwise; prefer the long file everywhere.

### 4.3 Loader in `tsf.data`

```python
def load_long(blocks=("block_7",), columns=None) -> pl.DataFrame: ...
def load_series(unique_id=DEFAULT_ID, with_exog=False, fill="forward") -> pl.DataFrame:
    """Single household, nulls handled the way the old notebooks did."""
```

The old notebooks, after exploding, applied:
`data.filter(y.is_null().sum().over(id) < 100).with_columns(y.forward_fill().over(id))`.
Keep this as the default `fill="forward"` behaviour, so results stay comparable with the original runs. Keep `fill=None` for chapter 14.

**Acceptance:** `load_series()` returns `MAC000193` with columns `unique_id, ds, y`, a 30-minute frequency and no nulls. Print the row count and date range in `00-data.qmd`.

## 5. Phase 3: Shared evaluation setup and MLflow

This makes cross-model comparison possible. Build it **before** migrating chapters.

### 5.1 `tsf/config.py`

```python
DATA_DIR = PROJECT_ROOT / "data" / "london_smart_meters"
DEFAULT_ID = "MAC000193"
DEFAULT_BLOCK = "block_7"
FREQ = "30m"            # polars-style freq used by Nixtla with polars frames
SEASON_LENGTH = 48      # daily; weekly = 336
H = 48                  # one day ahead
N_WINDOWS = 1
STEP_SIZE = 48
LEVELS = [80, 95]
SEED = 42

PROTOCOLS = {
    "single-h48": dict(ids=[DEFAULT_ID], h=48, n_windows=1, step_size=48),
    "single-h48-cv10": dict(ids=[DEFAULT_ID], h=48, n_windows=10, step_size=48),
    "block7-h48": dict(ids="block_7", h=48, n_windows=1, step_size=48),
}
```

- `PROJECT_ROOT` must be found robustly, because Quarto runs each chapter with its own directory as the working directory. Walk up to the folder containing `_quarto.yml`.
- `step_size` was 1 in some notebooks and 48 in others. With `n_windows=1` it has no effect. Standardise on 48 and say so in `03-baselines.qmd`.
- **The holdout must be identical across chapters:** the last `H` points of the series. State the exact train end and test window dates in chapter 3 (computed, not typed).

### 5.2 `tsf/evaluation.py`

One function that every chapter uses for scoring:

```python
def score(cv_df, models, train_df, protocol: str, season_length=SEASON_LENGTH, levels=None) -> pl.DataFrame:
    """Return long frame: unique_id, cutoff, model, metric, value.
    Point metrics: mae, rmse, mase (seasonality 48), smape.
    If levels: winkler_{l}, coverage_{l}, and crps via utilsforecast scaled_crps when quantiles exist."""
```

Use `utilsforecast.evaluation.evaluate` and `utilsforecast.losses`, plus `tsf.metrics.winkler_score`. Aggregate across series and windows with the mean.

### 5.3 `tsf/tracking.py` (MLflow)

Storage: SQLite backend plus a local artifact store, both gitignored.

```python
TRACKING_URI = f"sqlite:///{PROJECT_ROOT/'mlflow.db'}"
ARTIFACT_ROOT = PROJECT_ROOT / "mlruns"

def setup(protocol: str):            # set tracking uri; experiment name = f"london-{protocol}"
def log_forecast_run(
    *, chapter: str, model: str, family: str, iteration: str,
    params: dict, metrics: dict[str, float], protocol: str,
    forecasts: pl.DataFrame | None = None, fig=None, fit_seconds: float | None = None,
) -> str: ...
def latest_runs(protocol: str | None = None) -> pd.DataFrame: ...   # for chapter 99
```

Conventions:

- **Experiment = protocol** (for example `london-single-h48`). Runs inside one experiment are directly comparable. Never mix protocols in one leaderboard.
- **Tags:** `chapter` (for example `05-arima`), `family` (`baseline | ets | arima | regression | theta | mstl | prophet | tbats | ml-linear | ml-tree | ml-boosting | ensemble | probabilistic | conformal | bayesian`), `model` (display name, for example `AutoARIMA`), `iteration` (short slug such as `v1-default`, `v2-fourier-k10`, `v3-exog-temp`), `git_sha`, `protocol`.
- **Params:** model hyperparameters, features used (lags, date features, transforms), and exogenous columns. Flatten nested dicts; keep values under 500 characters.
- **Metrics:** `mae, rmse, mase, smape`; plus `winkler_80, winkler_95, coverage_80, coverage_95, crps` for probabilistic runs; plus `fit_seconds`.
- **Artifacts:** `forecasts.parquet` (unique_id, ds, y, prediction, intervals) and optionally `forecast.html` (plotly).
- **Idempotency:** each render re-executes chapters, which would duplicate runs. The run name is `f"{chapter}/{model}/{iteration}"`. `latest_runs()` keeps only the most recent run per (protocol, chapter, model, iteration). Do not delete old runs; history is useful.
- **Iterations** are how the owner compares "model iterations". Each meaningful variant in a chapter (for example ARIMA default, then seasonal, then with Fourier terms) gets its own `iteration` slug, logged in order. Chapter 99 then plots improvement within each family.
- Keep MLflow quiet in rendered output: set `logging.getLogger("mlflow").setLevel(logging.WARNING)` and disable autologging.

**Acceptance:** a scratch script logs two dummy runs, and `latest_runs()` returns them. `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` shows them.

### 5.4 Move the utils

- `metrics_utils.py` becomes `src/tsf/metrics.py`; also add `coverage()`.
- `plotting_utils.py` becomes `src/tsf/plotting.py`.
- `summary_utils.py` becomes `src/tsf/summaries.py`.
- Keep the public function names, so migrated chunks need only an import change (`from tsf.plotting import plot_acf_pacf`).
- Delete the root-level files once nothing imports them.

## 6. Phase 4: Quarto book scaffold

### 6.1 `_quarto.yml`

```yaml
project:
  type: book
  output-dir: _book

book:
  title: "Applied Time Series Forecasting"
  subtitle: "A hands-on manual with London smart meter data"
  author: "Huy Dang"
  chapters:
    - index.qmd
    - part: "Foundations"
      chapters: [chapters/00-data.qmd, chapters/01-eda.qmd, chapters/02-decomposition.qmd]
    - part: "Statistical models"
      chapters: [chapters/03-baselines.qmd, chapters/04-exponential-smoothing.qmd,
                 chapters/05-arima.qmd, chapters/06-regression.qmd,
                 chapters/07-statistical-models.qmd, chapters/08-forecastability.qmd]
    - part: "Machine learning"
      chapters: [chapters/09-feature-engineering.qmd, chapters/10-target-transforms.qmd,
                 chapters/11-machine-learning.qmd, chapters/12-ml-strategies.qmd,
                 chapters/13-ensembles.qmd]
    - part: "Real-world data and many series"
      chapters: [chapters/14-missing-data.qmd, chapters/15-local-forecasting.qmd,
                 chapters/16-global-vs-local.qmd]
    - part: "Probabilistic forecasting"
      chapters: [chapters/17-probabilistic-intervals.qmd, chapters/18-conformal-prediction.qmd,
                 chapters/19-bayesian-forecasting.qmd]
    # - part: "Deep learning"   (added after owner review)
    - part: "Comparison"
      chapters: [chapters/99-model-comparison.qmd]
  appendices:
    - appendix/a-forecast-scoring.qmd
    - appendix/b-conformal-prediction.qmd
    - appendix/c-conformal-under-shift.qmd
    - appendix/glossary.qmd

format:
  html:
    theme: cosmo
    css: custom.css
    toc: true
    toc-depth: 3
    code-fold: true
    code-tools: true
    number-sections: true
    highlight-style: github
    code-overflow: scroll
    html-math-method: katex

execute:
  freeze: auto
  cache: false
  warning: false
  message: false
  error: false

jupyter: python3   # or the registered kernel, see Phase 1 step 6
```

- `freeze: auto` means each chapter re-executes only when its source changes. **Commit `_freeze/`**, so the book renders without the data and without long runs. Remove `_freeze/` from `.gitignore` if it is listed.
- `chapters/99-model-comparison.qmd` must set `execute: freeze: false` in its front matter, so it always reads the current MLflow state.
- `embed-resources` is off for a book (it is per page and slow). Set `plotly` to load once from a CDN: in `tsf.plotting.setup_plotly()`, use `pio.renderers.default = "notebook_connected"`.

### 6.2 `.gitignore` additions

```
mlruns/
mlflow.db
_book/
.quarto/
.jupyter_cache/
*.ipynb_checkpoints
```

### 6.3 `AGENTS.md`

Copy `takehome-assignments/flexa/AGENTS.md` and adapt it:

- **Audience:** the owner as a learner, and future readers. They want understanding and intuition, not just results. This differs from flexa, where the audience was a hiring team: here, explanation depth is wanted, but still in bullets and short paragraphs.
- Keep: no em dashes, finding then number then implication, computed numbers via `N[...]`, chunk `label` plus caption, plotly, `to_markdown()`, fixed seeds, every model compared with the baselines from chapter 3.
- Add: the chapter template (section 7.1) and MLflow logging rules (section 5.3).
- Add: "Plot at most 2 weeks of half-hourly data unless the point is long-range structure; downsample otherwise and say so." This keeps the rendered HTML small; the old notebooks were 10 to 50 MB because of full-resolution plots.

### 6.4 `index.qmd`

- What the book is, who it is for, and how to read it.
- A learning-path table: chapter, question it answers, models, prerequisites.
- How to set it up (uv, data, render, `mlflow ui`).
- The shared evaluation setup in one paragraph (household, horizon, holdout, metrics), with a link to chapter 3.

## 7. Phase 5: Migrate and rewrite chapters 0 to 16.3

### 7.1 Chapter template (model chapters)

Use these sections in order. Skip a section only when it truly does not apply, as in the data, EDA and feature engineering chapters.

1. **Why this chapter**: the question it answers and where it sits in the path (2 to 4 bullets).
2. **Intuition**: plain-language explanation, an analogy if useful, and one picture.
3. **The model in depth**: math in LaTeX. Define every symbol. Cover the key equations (for example ETS state-space form, ARIMA backshift notation, the Theta decomposition), what the parameters mean, and how they are estimated.
4. **Assumptions and failure modes**: when it works, when it breaks, and what that looks like on this data.
5. **Implementation**: the library calls, with links to the docs (and source where useful). Note what the library does automatically (for example AutoARIMA search space, AutoETS model selection by AICc).
6. **Fit on London data**: one iteration per variant, each logged with `tsf.tracking.log_forecast_run`.
7. **Diagnostics**: residuals, ACF of residuals, Ljung-Box, and forecast vs actual over the holdout.
8. **Results**: a table of this chapter's runs plus the chapter 3 baselines, read from MLflow with `latest_runs()` filtered to this chapter and the baselines. Write the conclusion with computed numbers.
9. **Takeaways**: 3 to 6 bullets, including when to reach for this model in practice.
10. **Exercises** (optional, 2 or 3): things the reader can change to build intuition.
11. **Further reading**: fpp3 chapter, Nixtla docs, original paper.

Front matter of each chapter:

```yaml
---
title: "ARIMA"
execute:
  cache: false
---
```

### 7.2 Migration procedure (per notebook)

1. Run `uv run quarto convert <old>.ipynb -o chapters/<new>.qmd`. Then use `git mv` semantics: delete the old `.ipynb` in the same commit once the new chapter renders.
2. Replace the data-loading boilerplate with `from tsf.data import load_series` (or `load_long` for multi-series chapters).
3. Replace hard-coded `h`, `freq`, `season_length`, `n_windows` and ids with `tsf.config` constants.
4. Replace `from plotting_utils import ...` with `from tsf.plotting import ...` (same for the other utils).
5. Replace ad-hoc `evaluate(...)` calls with `tsf.evaluation.score(...)` plus `tsf.tracking.log_forecast_run(...)`.
6. Add `#| label:` to every chunk, and `#| fig-cap:` or `#| tbl-cap:` where it produces output. Remove chunks that only print `df.head()` with no teaching purpose.
7. Remove debugging leftovers and dead code. Remove `pip install` cells.
8. Rewrite the prose to the template and the AGENTS.md rules. Keep the owner's existing explanations where they are correct; they are the starting point, not to be thrown away.
9. Render the single chapter: `uv run quarto render chapters/<new>.qmd`. Fix errors. Check that the numbers quoted in the text match the output.
10. Commit: `git commit -m "chapter <n>: migrate <topic> to qmd"`.

**Pilot first:** do chapters 00, 03, 04 and 05 end to end, then **stop and check them against this plan** (template, MLflow runs, rendering time, HTML size). Adjust the template or helpers before doing the rest.

### 7.3 Per-chapter notes

| New | Old | Models / content (from the scan) | Specific work |
|---|---|---|---|
| 00-data | 0 | Kaggle download | Explain the dataset (5,567 households, 2011 to 2014, ACORN groups, Dark Sky weather; verify numbers from the data). Show `scripts/download_data.py` and `prepare_data.py` logic with `eval: false`, then load the processed file and summarise it. Explain the shared evaluation setup. **Write all the prose: none exists.** |
| 01-eda | 1 | EDA, missingness heatmap, weather | **No prose exists.** Write the full narrative: daily and weekly seasonality, level changes, missing data, weather correlation, and implications for modelling. Replace the seaborn heatmap with `tsf.plotting.plot_data_availability_heatmap`, or keep seaborn as a static image. Downsample big plots. |
| 02-decomposition | 2 and 2-fixed | `seasonal_decompose`, STL, MSTL, Fourier, tsfeatures | Base it on `-fixed` (structured). Pull in anything unique from the other version, for example the LinearRegression on Fourier terms. 2-fixed is 49 MB: limit plotted ranges. |
| 03-baselines | 3 | Naive, SeasonalNaive, HistoricAverage, RandomWalkWithDrift | **Defines the evaluation setup and metrics** (MAE, RMSE, MASE, sMAPE: definitions with formulas). Log all baselines; every later chapter compares against `SeasonalNaive`. |
| 04-exponential-smoothing | 4 | SES, Holt, Holt-Winters, AutoETS | ETS taxonomy (error, trend, season), state-space equations, AICc selection. One iteration per variant. |
| 05-arima | 5 | ARIMA, AutoARIMA | Stationarity, ADF/KPSS, differencing, ACF/PACF identification, SARIMA with season 48 (and why 336 is impractical), AutoARIMA search. |
| 06-regression | 6 | Linear regression, Fourier, MSTL, AutoARIMA with exog (dynamic regression), Prophet | Explain OLS assumptions, the autocorrelated-errors problem, then dynamic regression. Prophet as a decomposable GAM. Iterations: temperature only, + calendar, + Fourier, dynamic regression. |
| 07-statistical-models | 7 | Theta, AutoTheta, DynamicOptimizedTheta, TBATS, MSTL, Prophet | Theta decomposition math, TBATS components, MSTL plus a non-seasonal model on the remainder. |
| 08-forecastability | 7.5 | AutoARIMA, entropy / CoV style measures | **No prose exists.** Explain forecastability metrics (coefficient of variation, spectral entropy, tsfeatures), and link the results to why some households are harder. |
| 09-feature-engineering | 8 | Lags, rolling windows, date features (mlforecast) | No model metrics needed. Explain each feature family and leakage. |
| 10-target-transforms | 9 | Differences, LocalStandardScaler, GlobalSklearnTransformer | Almost no prose: write it. Log runs comparing transforms with a fixed model (for example LightGBM) so chapter 99 can show the effect. |
| 11-machine-learning | 10 | LinearRegression, DecisionTree, RandomForest, XGBoost, LightGBM | Big chapter (18 MB): trim plots. Explain each learner briefly with its bias/variance trade-off, plus SHAP for the best one. Iterations: no exog, then + exog. |
| 12-ml-strategies | 11 | Recursive, direct, DirRec, multi-output (XGBoost) | Explain each strategy with a diagram (mermaid or a static figure). Log one run per strategy. |
| 13-ensembles | 12 | SES, Holt-Winters, AutoETS combined | **No prose exists.** Cover simple average, median, weighted average (by inverse validation error), and why combinations work. Log ensemble runs. |
| 14-missing-data | 13 | Imputation strategies (several households) | Uses `fill=None`. Compare imputation methods on artificially masked data; log with protocol `block7-h48`, or a dedicated `imputation` protocol if the metric is reconstruction error rather than forecast error. |
| 15-local-forecasting | 14 | SeasonalNaive, AutoETS, MSTL, XGBoost per series | Protocol `block7-h48`. Explain local models; per-series metric distribution plots. |
| 16-global-vs-local | 15 | Same models plus LightGBM global | Protocol `block7-h48`. Math framework for pooled models; when global wins. |
| 17-probabilistic-intervals | 16.1 | ARIMA, AutoETS, MSTL, SeasonalNaive, XGBoost intervals | Its first markdown cell begins with `---` (YAML inside a markdown cell): fix it during conversion. Log `winkler_*`, `coverage_*` and `crps`. |
| 18-conformal-prediction | 16.2 | ConformalIntervals (`n_windows=100`) | Calibration windows add cost; record `fit_seconds`. |
| 19-bayesian-forecasting | 16.3 | Bayesian (check whether jax or numpyro is used) | Confirm dependencies. Explain priors, posterior predictive and MCMC versus VI. |
| appendix a/b/c | supplements | Scoring, conformal theory, conformal under shift | Light touch: convert, add labels, check that it renders. No MLflow logging needed (synthetic data). |

### 7.4 `99-model-comparison.qmd`

Reads MLflow with `tsf.tracking.latest_runs()`. Sections:

1. **How to read this chapter**: protocols, metrics, and why only runs from the same protocol are compared.
2. **Leaderboard per protocol**: sortable table (model, family, chapter, iteration, MAE, RMSE, MASE, sMAPE, fit_seconds), with the SeasonalNaive row highlighted. Use `itables` (add the dependency) or a plain `to_markdown()` table.
3. **Accuracy vs cost**: scatter of MASE vs `fit_seconds` (log x-axis), coloured by family.
4. **Iterations within a family**: line or dot plot of MASE by iteration order per family. This shows what each refinement bought.
5. **Probabilistic leaderboard**: Winkler, coverage vs nominal, CRPS.
6. **Forecast overlays**: actual vs the top 5 models over the holdout, loaded from the `forecasts.parquet` artifacts.
7. **Global vs local** (`block7-h48`): per-series MASE distribution by model.
8. **Takeaways**: computed winners per family and overall, with the gain over SeasonalNaive in percent.

Front matter: `execute: freeze: false`. Render it last.

## 8. Phase 6: Verify and hand back

1. Delete `_freeze/`, `mlflow.db` and `mlruns/`, then do a **full clean render**: `uv run quarto render`. All chapters in scope must execute without errors.
2. Record the wall-clock time per chapter in `README.md` (a "render times" table).
3. Check the HTML size per chapter in `_book/`. Flag any chapter over 5 MB.
4. Open `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` and check that every experiment has the expected runs and tags.
5. Search the `.qmd` files for em dashes (`—`) and remove them.
6. Check that every number in the prose comes from `N[...]` inline expressions or is clearly static (for example dataset facts with a source).
7. Update `README.md`: setup, data, render, MLflow, the old-to-new file mapping, and known limitations.
8. Write `plans/handoff-report.md`:
   - what was done, and any deviations from this plan with reasons
   - open questions
   - the chapter 99 leaderboard (top 10)
   - problems found in the original analysis (for example wrong conclusions or leakage)
   - a proposal for chapters 17 to 21 (renumbered 20 to 24): the dependencies they need, expected run time on CPU or Apple MPS, and whether to share one neuralforecast training wrapper
9. **Stop.** Do not start the deep learning chapters. The owner reviews first.

## 9. Risks and how to handle them

| Risk | Mitigation |
|---|---|
| Rebuilt preprocessing differs from the original, so numbers change vs old notebooks | Expected and acceptable (the owner chose to re-run everything). Note big differences in the handoff report. Before deleting each old `.ipynb`, compare old vs new metrics for chapters 3 to 5 as a sanity check. |
| prophet / sktime / tsfeatures install problems on Python 3.14 or macOS arm64 | Try `uv add` first. If a package fails, document it and isolate it in an optional group. Do not silently drop the chapter content: mark the chunk `eval: false` and explain why. |
| Long renders (AutoARIMA with season 48, TBATS, conformal with 100 windows) | `freeze: auto`, plus commit `_freeze/`. Restrict the training window (for example the last 8 to 12 weeks) when the old notebook did. State the window in the text. |
| Duplicate MLflow runs from re-rendering | `latest_runs()` dedupes by (protocol, chapter, model, iteration). |
| Quarto runs chapters with cwd = `chapters/` | `tsf.config.PROJECT_ROOT` finds the root by walking up to `_quarto.yml`. Never use relative paths like `"data/..."` in chapters. |
| Large HTML from plotly | `notebook_connected` renderer, plotting windows of 2 weeks or less, and downsampling. |
| Kaggle credentials | Read only via the Kaggle client. Never print, copy or commit `kaggle.json`. |

## 10. Definition of done (this handoff)

- [ ] `uv sync` from a clean clone creates a working environment. `uv.lock` committed.
- [ ] `scripts/download_data.py` and `scripts/prepare_data.py` rebuild `data/` from scratch.
- [ ] `src/tsf` package with config, data, evaluation, tracking, metrics, plotting and summaries.
- [ ] Chapters 00 to 19 (old 0 to 16.3) and appendices A to C plus the glossary exist as `.qmd`, follow the template, and render.
- [ ] Old `.ipynb` files for 0 to 16.3 and the supplements removed. 17 to 21 untouched.
- [ ] Every model run in scope is logged to MLflow with the required tags and metrics.
- [ ] `99-model-comparison.qmd` renders leaderboards and iteration plots from MLflow.
- [ ] Full clean `uv run quarto render` succeeds; `_freeze/` committed.
- [ ] `README.md`, `AGENTS.md` and `index.qmd` written. `plans/handoff-report.md` written.
- [ ] All work on branch `quarto-migration`, not pushed.
