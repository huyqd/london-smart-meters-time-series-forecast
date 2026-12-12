# Brief: migrate one of the last notebooks, in one pass (code, results and interpretation)

You migrate one old Jupyter notebook to a finished chapter of a Quarto book ("Applied Time Series Forecasting",
London smart meter data). Unlike earlier batches, you can **run your whole chapter for real** against a private
scratch copy of the MLflow store, so you write the code, read the real numbers, and write the interpretation and
Takeaways in the same pass. Several agents work in parallel in the same checkout, and the coordinator is rendering
other chapters at the same time.

Project root: `/Users/h33662/Projects/self/london-smart-meters-time-series-forecast`.

## Read first

1. `plans/chapter-migration-brief.md`: structure, conventions and the "Lessons" list (all still apply, including
   `#| output: asis` on every chunk that prints a markdown table, and converting NaN to `None` before
   `to_markdown(missingval="-")`).
2. `plans/interpretation-brief.md`: how to check claims, the noise rule, re-render-safe wording, Takeaways.
3. `AGENTS.md` (house style; no em dashes).
4. Reference chapters for code, tone and depth: `chapters/05-arima.qmd`, `chapters/11-machine-learning.qmd`,
   `chapters/13-ensembles.qmd` (noise checks, computed wording), `chapters/15-local-forecasting.qmd` (panel and
   per-household analysis).
5. The shared package `src/tsf/` (`config`, `data`, `evaluation`, `tracking`, `runner`, `cvrun`, `plotting`). New in
   `tsf.evaluation`, use these instead of writing your own:
   - `window_mae(frame, column="y_hat")`: MAE per window.
   - `paired_compare(a, b, a_col, b_col, by="cutoff" | "unique_id")`: mean difference, standard error, `t`, wins,
     verdict (`|t| >= 2` or "not distinguishable"). Works on two CV frames or two logged `forecasts.parquet`.
   - `score_by_series(cv, models, train_df)`: per-series metrics for multi-series chapters.
6. `plans/review/leaderboard-snapshot.md` (best run per chapter) and your old notebook.

## Rules

1. **Do NOT run `quarto render`.** The coordinator renders each chapter right after you report.
2. **Use a private scratch MLflow store** for every run of your code:
   ```bash
   uv run python scripts/scratch_mlflow.py /tmp/NN-slug/ml
   export TSF_MLFLOW_DIR=/tmp/NN-slug/ml MLFLOW_DISABLE_AGENT_HINT=1
   ```
   With that set you **may log** (the scratch store has its own artifact folder), so your results tables, read with
   `tracking.latest_runs`, show your own runs next to the earlier chapters. Never run code that logs without
   `TSF_MLFLOW_DIR` set. Check with `echo $TSF_MLFLOW_DIR` in the same shell before running.
3. **Edit only your own files** (listed in your assignment). Do not edit `src/tsf/`, `_quarto.yml`, `AGENTS.md`,
   `pyproject.toml`, `uv.lock`, other chapters, or the old notebooks. Ask for shared changes in your report.
4. **No git writes.** Scratch scripts in `/tmp/NN-slug/`, never in the repo. Multiprocessing scripts need a real
   file with an `if __name__ == "__main__":` guard.
5. **Compute:** the coordinator is rendering and timing other chapters on this machine. Keep runs reasonable: a full
   run of your chapter is fine a few times, but do not run things in a loop, do not start background jobs, and keep
   any single run under about 10 minutes.
6. **Budget for the real render: about 10 minutes per chapter** on CPU. Choose training windows, model sizes and
   numbers of windows to fit, and state the choices in the text.

## Chapter rules

- Template, MLflow conventions and protocols as in the migration brief: `chapter` = file name without `.qmd`,
  `family` from `tracking.FAMILIES`, `iteration` slugs `v1-...` in the order tried, both `single-h48` and
  `single-h48-cv10` for single-household chapters, `block7-h48` on `tsf.data.load_panel()` for multi-household ones.
- **Comparable metrics across the book:** point metrics from `tsf.evaluation.score` (mae, rmse, mase, smape) and,
  for interval forecasts, its `coverage_80`, `coverage_95`, `winkler_80`, `winkler_95` (pass
  `levels=config.LEVELS`). These names are the ones used across chapters. You may log extra metrics (for example a
  CRPS or pinball loss) but name them clearly, define them in the text, and do not compare them across chapters
  unless the other chapter computes the same thing.
- Always show the references next to your models, read from MLflow in code: weekly and daily `SeasonalNaive`
  (`03-baselines`), the best ETS (`04-exponential-smoothing`, `v4-ana-s48`), the best ARIMA (`05-arima`,
  `v4-sarima-200-011-s48`), and the best run of the closest earlier chapter. Note when a reference was chosen as
  best on the same windows.
- Run the paired noise check (`paired_compare`) for the main comparisons before ranking anything.
- Write the full interpretation and a `## Takeaways` section from the numbers you got. Directions that could move
  on a re-render use computed wording or an `assert` (see the interpretation brief).
- Check library defaults and behaviour you rely on; if something surprising happens, reproduce it on a toy example
  before writing it as a fact (chapter 12 found a real `mlforecast` bug this way).

## Deep learning chapters (20 to 24) also

- `torch` 2.15 and `neuralforecast` 3.4 are installed. Use `accelerator="cpu"` for reproducibility unless CPU makes
  the chapter impossible within budget (then say what you used and why). Set seeds (`random_seed` in neuralforecast
  models, `torch.manual_seed`), small models and a modest `max_steps`; report training time.
- `neuralforecast.cross_validation` with `refit=False` trains once and predicts every window; with `refit=True` it
  retrains per window. Choose what fits the budget and state it, because it changes what the 10-window score means
  compared with the statistical chapters (which refit per window).
- Neural networks are sensitive to scaling: state the `scaler_type` and input size used.
- Compare against the best non-neural models honestly with the noise check. A neural model that does not beat
  ETS/ARIMA on this household is a legitimate, useful result.

## Report

Write `plans/review/NN-slug.md` and return the same content as your final message (under 60 lines):

1. Files written and old notebook(s) replaced (do not delete them).
2. Variants logged (model, iteration, protocol, family) and **measured** runtime of your full chapter run.
3. Main results with the noise verdicts.
4. Bugs, library surprises and claims from the old notebook that did not hold.
5. What you verified by running, and risks for the real render (asserts that could trip, slow chunks).
6. Shared changes requested (not made).
