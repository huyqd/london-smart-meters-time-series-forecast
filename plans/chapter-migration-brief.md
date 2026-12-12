# Brief for chapter migration agents

You are migrating one chapter of a Quarto book ("Applied Time Series Forecasting", London smart meter data) from an old Jupyter notebook to a `.qmd` chapter. Several other agents are doing other chapters **at the same time in the same checkout**. Read this whole file first.

Project root: `/Users/h33662/Projects/self/london-smart-meters-time-series-forecast`. Python 3.14 environment is already installed (`uv run ...` or `.venv/bin/python`).

## What "done" means for you

Write the chapter file `chapters/NN-slug.qmd` (named in your assignment) so that, **when someone later renders it, it runs without errors and logs its model runs to MLflow**. You do **not** render it yourself. Someone else renders all chapters one after another afterwards, and then the interpretation of results is written with the real numbers in front of them.

Also write a short review note `plans/review/NN-slug.md` (see "Report" below).

## Hard rules (parallel work, shared checkout)

1. **Do NOT run `quarto render`**, in any form, not even for one chapter.
2. **Do NOT call `tsf.tracking.log_forecast_run`, and do not run `run_statsforecast` / `run_variants` with `log=True`.** The MLflow database is shared and is being used by a timing-sensitive render. For smoke tests pass `log=False`.
3. **Keep compute light.** Another render is running and its fit times are being logged. Smoke tests only: a few seconds each, small slices (`series.tail(2000)`, one window, one or two variants). No full cross-validation, no full-series AutoARIMA/TBATS, nothing over about 20 seconds. Never start background jobs.
4. **Only create/modify your own files:** `chapters/NN-slug.qmd` and `plans/review/NN-slug.md`. Do NOT edit `_quarto.yml`, anything in `src/tsf/`, `AGENTS.md`, `pyproject.toml`, `uv.lock`, other chapters, or the old notebooks. If you need a shared change (a helper, a dependency, a config constant), do not make it: describe it in your report and work around it inside your chapter.
5. **Do NOT run any git command that writes** (no add, commit, checkout, stash, reset, rm). Reading (`git log`, `git show`) is fine.
6. **Do not delete the old notebook.** The coordinator removes it after the chapter renders.
7. Never print or copy `~/.kaggle/kaggle.json`. Scratch scripts go in `/tmp/<your-chapter>/`, never in the repo. Scripts that use multiprocessing (for example `tsfeatures`) must be real files with an `if __name__ == "__main__":` guard, not stdin.

## What to read first

1. `AGENTS.md` (writing rules, chapter template, MLflow rules). Follow it exactly. No em dashes anywhere.
2. Finished chapters as the style and code reference: `chapters/04-exponential-smoothing.qmd`, `chapters/05-arima.qmd`, `chapters/06-regression.qmd` (and `03-baselines.qmd` for metrics). Match their structure, tone, depth of math, use of `N = {}` and inline `` `{python} ...` ``.
3. The shared package, to know what exists: `src/tsf/config.py`, `data.py`, `evaluation.py`, `tracking.py`, `runner.py`, `cvrun.py`, `plotting.py`, `summaries.py`.
   - `tsf.data`: `load_series(unique_id, with_exog, fill)` (default household, forward-filled), `load_long(blocks, columns)`, and `load_panel(block, max_nulls, common_end, columns, fill)` which returns the 34 block 7 households that have fewer than 100 gaps and end on the common last day (use it for any multi-household chapter).
   - `tsf.runner.run_statsforecast(series, [Variant(...)], protocol=, chapter=, family=, log=)`: StatsForecast models, one `Variant` per model, each may set `input_size`.
   - `tsf.cvrun.run_variants(series, [CVVariant(...)], ...)`: engine-agnostic. Each `CVVariant` supplies `cross_validate(cfg) -> pl.DataFrame` (use it for MLForecast or any custom cross-validation).
   - `tsf.evaluation`: `score(cv, models, train_df, levels)`, `score_wide`, `metrics_dict`.
   - `tsf.tracking`: `latest_runs(protocol, chapter)`, `forecast_frame`, `FAMILIES`.
4. The old notebook(s) named in your assignment. Treat them as a source of **explanations and code ideas, not of facts** (see lessons below).
5. `plans/quarto-migration-plan.md` section 7 (chapter template and per-chapter notes).

## Chapter structure

Use the template in `AGENTS.md`: Why this chapter, Intuition, The model in depth (equations, every symbol defined), Assumptions and failure modes, Implementation (what the library does automatically, with doc links), Fit on London data (variants, each an MLflow iteration), Diagnostics where it applies, Results, Takeaways, Exercises, Further reading. Data, EDA and feature chapters may skip sections that do not apply. Keep the old notebook's good explanations (reword to the house style), drop its filler.

**Results and interpretation are special in this batch.** Because you cannot render:

- Write the full **Results** section as code: tables read from MLflow with `tracking.latest_runs`, next to the reference rows from earlier chapters, and a `numbers` chunk that computes every figure you will want to quote into `N`.
- You may write result bullets **only if each number and each ranking in them comes from `N`** and the sentence does not assert anything the numbers have not been computed to show (for example, build "best model" from the table, not from your expectation). No causal explanations of results, no "because", no hypotheses about why one model won.
- **Leave out the `## Takeaways` section** and any bullet whose truth depends on results. List what you would want to say, and the numbers needed to check it, in your review note instead. The coordinator will add them after seeing the rendered numbers.
- Everything that does not depend on results (theory, assumptions, implementation notes, exercises, reading list) is fully yours to write.

## Protocols, MLflow and comparability

- Single-household chapters log **both** `single-h48` (one test day) and `single-h48-cv10` (10 daily windows) like chapters 04 and 05. Multi-household chapters use `block7-h48` on `tsf.data.load_panel()` (see `config.PROTOCOLS`). Never invent a new protocol or metric name.
- Each model fit that appears in a results table is logged once per protocol via `run_statsforecast` or `run_variants` with `chapter="NN-slug"` (the file name without `.qmd`) and a `family` from `tracking.FAMILIES`.
- `iteration` slugs have a numeric prefix in the order tried: `v1-...`, `v2-...`. `model` is shared across iterations of the same model.
- Put the hyperparameters, features and exogenous columns that define a variant in `params`.
- Always show the reference baselines next to your models: weekly `SeasonalNaive` (`chapter="03-baselines"`, iteration `v2-weekly-s336`) and daily (`v1-daily-s48`), and the best earlier model where relevant (for example ETS `v4-ana-s48` from `04-exponential-smoothing`, ARIMA from `05-arima`). A model that does not beat the weekly seasonal naive on `single-h48-cv10` is not a result, and the text must be able to say so honestly.
- Budget: the whole chapter should render in **under about 10 minutes** on a laptop. Use `input_size` (a short training window, for example 8 weeks) or fewer variants if needed, and say so in the text.

## Lessons from the first chapters (each of these happened)

- **Never copy a number or a result claim from the old notebooks.** Old notebooks contained hand-typed "typical results" tables and conclusions such as "trend is flat" and "residuals are close to white noise" that were false when measured. Reuse only explanations of how a method works.
- **Never write an interpretive sentence you have not computed.** In every draft so far, at least one claim ("lag 1 autocorrelation drops from 0.48 to 0.48", "no better than the average", "very small gamma") was wrong once the numbers appeared. Quote numbers from `N`; verify directions (higher/lower, better/worse) with code, for example with an `assert`.
- **Check library defaults and set them explicitly.** Example: `AutoETS(model="AAA")` silently used a damped trend because `damped=None` lets the fit choose. Example: `smape` in utilsforecast lies in 0 to 1, not percent. Read the docstring of anything you configure.
- **A forecast can look fine while the fit failed.** Check that likelihood/AIC are finite for statistical models where available, and say so.
- **Automatic selection (AutoETS, AutoARIMA, AIC) optimises one-step fit.** Do not assume it picks the best multi-step model; include a hand-specified alternative when the chapter is about an auto model.
- **Zeros exist** (the default series has 117 exact zeros): multiplicative models and plain log transforms fail. Handle or demonstrate it.
- **NaN is not null in polars.** Use `drop_nans` / `is_not_nan` for fitted values that start with NaN.
- **The single-day protocol is noisy.** Rankings on `single-h48` often flip on `single-h48-cv10`. Always compute and show both, and tell the reader which to trust.
- **Do not hard-code values that a chunk can compute**, including facts about the data (counts of households, number of zeros). Fixed facts from `tsf.config` are fine.
- **The default household is unusual** (daily peak at 10:30, while 72% of block 7 peaks in the evening). Do not generalise from it to "households".
- Inline expressions: `` `{python} f"{N['x']:.2f}"` `` for formatted values. Anything with quotes or braces goes inside an f-string in the expression. A table printed with `print(df.to_markdown(...))` renders as a real table **only if the chunk also has `#| output: asis`**; without it the table appears as raw pipe text in a code block and the `tbl-cap` caption is lost. `missingval="-"` only applies to `None`, not NaN: convert NaN to `None` first.
- **An inline expression must never evaluate to an empty string**: Quarto then prints the literal `{python} ...` code. Give every conditional text a non-empty fallback.
- Use polars `.to_numpy()` on a column; a boolean polars *expression* does not have it. When in doubt, test the line in a scratch script.
- Plot at most two weeks of half-hourly data (or downsample and say so in the caption). Call `setup_plotly()` once. Every figure has a `fig-cap` that says what to look at; every table a `tbl-cap`.

## Verification you CAN do without rendering

- Extract the python chunks of your `.qmd` into a scratch script under `/tmp/<chapter>/` and run them with `NO logging and tiny slices` to catch typos, wrong column names and API mistakes (run cheap chunks for real; for expensive ones run on a short slice). Do this for every chunk you can.
- Check the YAML header, that every chunk has a unique `#| label:`, that figure labels start with `fig-` and table labels with `tbl-`, and that inline `` `{python} ...` `` expressions only use keys that a preceding chunk sets in `N`.
- Grep your file for em dashes and for hard-coded result numbers.

## Report

Write `plans/review/NN-slug.md` and also return the same content as your final message (keep it under 60 lines):

1. **Files written** and old notebook(s) replaced.
2. **Variants logged**: model, iteration slug, protocol, family, expected cost.
3. **Estimated render time** and the slowest chunk.
4. **What you verified** by running (which chunks, on what slice) and **what you could not**.
5. **Claims awaiting results**: a list of statements you expect to make after rendering, each with the exact `N` keys or table columns needed to check it. This is the coordinator's to-do list.
6. **Shared changes you wanted but did not make** (helpers, dependencies, config), and any use of `sktime` (we are trying to drop it; replace with `mlforecast`, `statsforecast` or plain pandas/numpy where that is cheap, and say what you did).
7. **Risks**: anything likely to fail on render.
