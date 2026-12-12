# Brief: check a rendered chapter, fix bugs and wrong claims, add interpretation

You own one chapter of a Quarto book ("Applied Time Series Forecasting", London smart meter data). The chapter
has already been **rendered once**: its real numbers exist. Your job is to make it **correct and finished**:

1. **Find and fix bugs**: code that runs but is wrong (wrong denominator, wrong comparison set, a figure that
   is never displayed, a leak of future data, a mislabelled column, a metric on the wrong scale, a "best"
   chosen on the evaluation data without saying so, and so on).
2. **Find and fix wrong claims**: every sentence that states a fact or a direction (better, worse, larger,
   "about half", "close to") must match the rendered numbers. Fix or delete what does not.
3. **Add the interpretation**: result bullets and a `## Takeaways` section grounded in the numbers.

Read these first:

- `AGENTS.md` (house style and chapter template; no em dashes anywhere).
- `plans/chapter-migration-brief.md` (the earlier brief: its rules on parallel work and its "Lessons" list
  still apply, except where this file overrides them).
- Your chapter `chapters/NN-slug.qmd`, its rendered page `_book/chapters/NN-slug.html`, and its review note
  `plans/review/NN-slug.md`. **The review note's "claims awaiting results" list is your to-do list.**
- `plans/review/leaderboard-snapshot.md`: best run per chapter across the book, for cross-chapter context.
- Finished chapters as the reference for tone and for how results and takeaways read:
  `chapters/04-exponential-smoothing.qmd` and `chapters/05-arima.qmd`.

## Rules (several agents work in parallel in the same checkout)

1. **Do NOT run `quarto render`.** The coordinator renders all chapters one after another afterwards.
2. **Never write to the project MLflow database.** To run your chapter's code, first make a scratch copy and
   point the code at it:
   ```bash
   mkdir -p /tmp/NN-slug/ml && cp mlflow.db /tmp/NN-slug/ml/
   export TSF_MLFLOW_DIR=/tmp/NN-slug/ml MLFLOW_DISABLE_AGENT_HINT=1
   ```
   and **turn logging off** in your scratch run (`log=False` for `run_statsforecast` / `run_variants`, or the
   chapter's own `LOG` flag). Logging would also drop files into the real `mlruns/` folder, so it must stay off.
   Reading runs (`tracking.latest_runs`, `load_forecasts`) through the copy is fine: that is how the results
   tables get their numbers.
3. **Edit only** your chapter `.qmd` and your review note. Do not edit `src/tsf/`, `_quarto.yml`, `AGENTS.md`,
   other chapters, or the lockfile. If a shared change is needed, describe it in your report.
4. **No git writes.** Scratch scripts go in `/tmp/NN-slug/`, never in the repo. Scripts that use
   multiprocessing must be real files with an `if __name__ == "__main__":` guard.
5. Compute: no render is running now, so you may execute your whole chapter in a scratch script (logging off).
   Keep any single run under about 10 minutes and do not start background jobs.

## How to get the numbers

- The rendered HTML already shows every table and every inline number. Read it (strip tags with a small
  script) before running anything.
- When you need a number the chapter does not compute yet, add it to the chapter's `numbers` chunk (or a new
  small chunk) and **check it by running** that code in your scratch script against the copied database.
- Never put a number in prose by hand. Quote `N[...]` with an inline expression, as the chapter already does.

## Writing the interpretation

- Pattern: **finding, number, implication**. One idea per bullet.
- **Noise first.** Before calling one model better than another, check whether the difference is larger than
  its noise. A cheap yardstick: compute the per-window MAE of both models from the cross-validation frame (or
  the logged `forecasts.parquet`), take the paired differences over the 10 windows, and compare the mean
  difference with its standard error (`std / sqrt(n)`). If the gap is smaller than about two standard errors,
  say the models are **not distinguishable on this evidence**, and do not rank them. Add this as a small chunk
  where the chapter's main comparison depends on it.
- The single-day protocol (`single-h48`) is one day: never base a conclusion on it alone. Say when it disagrees
  with `single-h48-cv10`.
- **Directions must be robust to a re-render.** For any comparison whose direction could change if numbers
  move slightly, compute the wording in code (for example
  `N["vs_sn"] = "lower" if a < b else "higher"`) or guard the sentence with an `assert`, so a future re-render
  either keeps the sentence true or fails loudly. Use `assert` for structural facts, computed wording for
  close calls.
- Separate fact from interpretation. Explanations of *why* a model won are hypotheses: label them so, or test
  them. Do not repeat an explanation from the old notebooks unless you have checked it.
- Say when a "best" run was selected on the same windows it is scored on (this flatters it).
- Relate the chapter to the rest of the book using `plans/review/leaderboard-snapshot.md` (for example: does
  the best model here beat the weekly seasonal naive, the best ETS, the best ARIMA?). Read those reference
  numbers from MLflow in code, do not type them.
- `## Takeaways`: 4 to 6 bullets, each grounded in a number from `N`, including one practical "when to use
  this" bullet. Keep or improve the Exercises and Further reading sections.

## Report

Update `plans/review/NN-slug.md` (append a section "Second pass") and return the same content as your final
message, under 60 lines:

1. **Bugs found and fixed** (what, where, effect on numbers if known).
2. **Claims corrected**: old wording, new wording, and the number that decided it.
3. **Interpretation added**: which sections, which new `N` keys, which noise checks.
4. **Verified by running**: which chunks, against the copied database, and their output values.
5. **Not verified / risks for the re-render** (anything that could fail or flip).
6. **Shared changes requested** (not made).
