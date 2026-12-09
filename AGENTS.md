# AGENTS.md

Guidelines for writing and maintaining this book (applied time series forecasting on London smart meter data). Follow them so every chapter reads and behaves the same way. Adapted from `takehome-assignments/flexa/AGENTS.md`.

## Audience and goal

- The reader is a learner who wants to understand each model, not only run it.
- Explain intuition first, then the math, then the code, then the result on our data.
- Every model result must be comparable with every other one: same series, same split, same metrics.

## Writing

- Use bullets and short paragraphs. One idea per bullet.
- Lead with the finding, then the number that supports it, then the implication.
- Quantify. Avoid "large", "significant" or "strong" without a number.
- Separate fact from interpretation. Label hypotheses as hypotheses.
- Define every symbol in an equation the first time it appears.
- Do not use em dashes. Use commas, colons, parentheses or separate sentences.
- Use plain words. No marketing tone, no exclamation marks.
- Do not hard-code numbers in the text if a chunk can compute them. Collect them in an `N = {}` dict and quote with inline code: `` `{python} N['mae']` ``. Chapters that quote computed numbers need `execute: cache: false` (already the book default).

## Chapter template (model chapters)

1. **Why this chapter**: the question it answers and where it sits in the path.
2. **Intuition**: plain language, an analogy if useful, one picture.
3. **The model in depth**: equations in LaTeX, parameters, estimation.
4. **Assumptions and failure modes**.
5. **Implementation**: library calls, with links to the docs. Say what the library does automatically.
6. **Fit on London data**: one iteration per variant, each logged to MLflow.
7. **Diagnostics**: residuals, residual ACF, Ljung-Box, forecast vs actual.
8. **Results**: table of this chapter's runs next to the baselines, read from MLflow.
9. **Takeaways**: 3 to 6 bullets, including when to use the model in practice.
10. **Exercises** (optional) and **Further reading**.

Data, EDA and feature engineering chapters may skip sections that do not apply.

## Code

- Import shared logic from the `tsf` package: `tsf.config` (constants), `tsf.data` (loading), `tsf.evaluation` (scoring), `tsf.tracking` (MLflow), `tsf.plotting`, `tsf.summaries`.
- Never hard-code `h`, `freq`, `season_length`, the series id or file paths. Use `tsf.config`.
- Keep chunks small, one purpose each, with `#| label:` and a `fig-cap` or `tbl-cap`.
- Print tables with `to_markdown()` (convert polars to pandas first) or `itables` for long ones.
- Use plotly. Call `tsf.plotting.setup_plotly()` once per chapter.
- Plot at most two weeks of half-hourly data unless the point is long-range structure. Downsample otherwise and say so in the caption. (The old notebooks were 10 to 50 MB because of full-resolution plots.)
- Fixed seeds (`config.SEED`), relative paths only, no manual steps.
- Do not commit secrets. Never print or copy `~/.kaggle/kaggle.json`.

## MLflow logging

- Every model fit that appears in a results table is logged with `tsf.tracking.log_forecast_run`.
- Score with `tsf.evaluation.score`, then `metrics_dict`, so metric names are identical across chapters.
- **protocol**: the experiment, a key of `config.PROTOCOLS`. Only runs in the same protocol are compared.
- **family**: one of `tracking.FAMILIES`.
- **iteration**: slug with a numeric prefix, for example `v1-default`, `v2-fourier-k10`, in the order tried. This drives the "improvement across iterations" plots.
- Record the parameters, features and exogenous columns that define the variant in `params`.
- Pass `fit_seconds` and the forecast frame, so the comparison chapter can plot cost and overlays.

## Plots

- One message per plot. The caption says what to look at.
- Label axes with units. Use a log axis when scales differ by an order of magnitude, and say so.
- Hover is on by default. Do not turn it off.

## Before finishing a chapter

- Does it render from a clean state: `uv run quarto render chapters/<file>.qmd`?
- Do the numbers quoted in the text match the output?
- Are the runs logged and visible in `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`?
- Any em dashes? Remove them.
- Is anything claimed that the data does not support? Soften it or cut it.
