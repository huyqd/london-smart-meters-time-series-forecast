# Review note: chapter 15 (local forecasting)

## 1. Files written
- `chapters/15-local-forecasting.qmd`, `plans/review/15-local-forecasting.md`. Replaces `14.time-series-local-forecast.ipynb` (not deleted). Scratch: `/tmp/15-local/`.

## 2. Variants logged (all protocol `block7-h48`, chapter `15-local-forecasting`, 8-week `input_size`)
| model | iteration | family | cost (measured on 4-5 households, scaled) |
|---|---|---|---|
| SeasonalNaive | v1-daily-s48, v2-weekly-s336 | baseline | under 1 s |
| ETS | v1-ana-s48 (ANA, damped=False), v2-aaa-s48 (AAA, damped=False) | ets | about 0.14 s/household, about 5 s each |
| MSTL | v1-mstl-48-336 (trend: ETS ANN) | mstl | about 0.5 s/household, about 17 s |
| XGBoost (one per household) | v1-local-lags-rolling | ml-boosting | about 0.1 to 0.5 s/household, under 20 s |

## 3. Estimated render time
About 1 minute in total. Slowest chunk: MSTL (about 17 s) and local XGBoost (n_jobs=1, 100 trees). Plenty of headroom: the window or trees could be increased.

## 4. Verified
- Extracted all python chunks into a script and ran them on 5 households with the last 3,500 rows, `log=False`: every chunk executes (variants, per-household `evaluate`, wins, tail, pooled summary). Plotly chunks were executed up to the figure object.
- Checked: unique chunk labels, `tbl-` / `fig-` prefixes, no em dashes, every inline `N[...]` key is set earlier.
- Not run: `tracking.latest_runs` results table (no runs yet, by rule), the full 34-household fit, `fig`-rendering in Quarto. The assert that the mean per-household weekly-SN MASE equals the logged value only runs after the MLflow rows exist (it is in the chapter; it was disabled in the smoke test).
- `tracking.setup("block7-h48")` accepts the protocol (key exists in `config.PROTOCOLS`); `ids` there is the string `block_7`, unused by the runners.

## 5. Claims awaiting results (to be written after render)
- Which model has the lowest mean MASE, median MASE and mean MAE, and whether it beats weekly seasonal naive: table `tbl-results`, `tbl-pooled-vs-scale-free` (`best_mae`, `best_mase`, `best_median`, `ranks_agree`, `n_rank_diff`).
- Wins per household: `N['wins_all']`, `N['wins_stat']`, `top_all`, `top_stat` (one test day, so wins are weak evidence).
- Pooled MAE dominated by big households: `share_min`, `share_max` vs `share_equal`, `big5_share`, `scale_ratio`.
- Tail: `tail_worst_id`, `tail_worst_mase`, `tail_max_ratio`, `tail_best_n_above1`, `tbl-tail` (zero_share and scale of the worst households), `tail_worst_scale_rank`.
- Whether ETS_AAA (trend) is worse than ETS_ANA, whether MSTL beats weekly seasonal naive, whether local XGBoost wins anywhere: columns `mase` in `tbl-results` and `tbl-mase-household`.
- Cost of local fitting: `fit_per_series_*`, `fit_total`, `tbl-fit-seconds` (state n households x seconds).
- Later: compare with the global chapter (old notebook 15) using the same protocol and the `mase` column.
- Takeaways section deliberately omitted.

## 6. Shared changes wanted (not made)
- `tsf.evaluation`: a helper `score_by_series(cv, models, train_df)` returning per-household metrics (the chapter inlines `utilsforecast.evaluate`). Likely reused by the global chapter.
- No sktime used. `SklearnModel` from the old notebook replaced by a plain loop of `MLForecast` per household.
- Polars date features in `mlforecast` accept only callables on the datetime (`"dayofweek"` and `"hour"` strings fail); the chapter defines `minute_of_day`.

## 7. Risks
- The MLflow `latest_runs` keys on (protocol, chapter, model, iteration), so the two baseline rows must keep distinct iterations (they do).
- `coverage_80` for MSTL depends on MSTL returning intervals in `cross_validation` (worked in the smoke test); XGBoost has none, shown as `-`.
- `px.scatter` with `add_shape(row="all", col="all")` and `facet_col_wrap` was not rendered; if it errors, replace the diagonal by a trace per facet.
- Single test day: rankings and win counts may be unstable; the text says so.
- `load_panel` returns 34 households only if the processed parquet is the current one.

## Second pass

### 1. Bugs found and fixed
- `fig-scatter-weekly`: `add_shape(row="all", col="all")` drew a diagonal in the empty sixth facet (5 models in a 2 x 3 grid; the HTML has 6 shapes on x..x6). Added `exclude_empty_subplots=True`: 5 shapes now (checked).
- `fig-forecasts` caption said "with the three days before"; the history filter covers the test day and the two days before. Caption fixed.
- Book-wide, not fixed here: every `print(df.to_markdown())` table renders as preformatted text, not an HTML `<table>` (0 tables in this HTML, also in 04/05). Probably needs `#| output: asis`. See shared changes.

### 2. Claims corrected
- "a plain average of MAE mostly measures them [the 5 largest]" -> "gives them more than their share"; top-5 share of summed MAE is 22 to 27% (1.5 to 1.9 times the equal share 15%), below their 33% share of use. Asserted `share_max < 0.5` and `< big5_share`.
- Metrics section "50 times more energy, 50 times larger errors ... dominated by the largest" -> errors grow with use, more weight to large households (the max ratio is 24, and MAE grows less than proportionally).
- "differ in scale by a large factor" -> "by a factor of more than 20" (asserted `scale_ratio > 20`).
- "fewer than 100 [missing] per household" now attributed to the `load_panel` filter (`max_nulls=100`), which is what guarantees it.

### 3. Interpretation added
- New subsection "Are the differences larger than the noise?" (chunk `paired`, table `tbl-paired`): per-household MASE differences, mean, SE, sign test (scipy `binomtest`) for 9 pairs, plus all 10 pairs among the five non-ETS_ANA models. Keys: `paired`, `n_clear`, `clear_pairs`, `others_clear`, `n_others_pairs`, `xgb_borderline`, `mstl_mean_dir`, `mstl_count_dir`.
  - ETS_ANA - WeeklySN -0.184 (SE 0.063, 2.9 SE), 24/34, p=0.024: clear. ETS_ANA - ETS_AAA -0.108 (3.3 SE), 26/34: clear. ETS_ANA - LocalXGB -0.100 (2.1 SE), 23/34, p=0.058: borderline. LocalXGB, ETS_AAA, MSTL vs WeeklySN, and Weekly vs Daily: not distinguishable. MSTL vs WeeklySN +0.070 (0.7 SE), MSTL better on 13/34. Among others only DailySN vs ETS_AAA and DailySN vs LocalXGB pass.
- Wins bullets (`wins_baseline`=10, `n_winners`=5, `top_all_share`=38%); assert that mean MAE, mean MASE, median MASE and win count pick the same model.
- Pooled MAE vs MASE: 4 models change rank, as two swaps (DailySN/MSTL, ETS_AAA/LocalXGB), both within 2 SE (asserted, `swaps`, `swaps_all_noise`). MSTL mean vs median (`mstl_median` 0.903 rank 4 vs mean rank 5, `mstl_n_above_15`=6, `mstl_max`=3.33).
- Tail: `tail_worst_best_any`=1.54 (hard for every model), `n_all_above1`=4, `tail_zero_max`=0.003 (zeros do not explain it), `tail_n_weekly_better`=3 (hypothesis labelled). Default household MAC000193 is rank 5 worst for ETS_ANA (1.25 vs weekly 0.92), asserted in the tail.
- Cost: totals per model and a labelled linear extrapolation to 10,000 households (`fleet_min_*`; about 20 min ETS, 80 min MSTL on one core).
- New "Compared with the single-household chapters" (chunk `cross-chapter`, reads `single-h48-cv10` from MLflow): ETS ANA beats weekly SN on both (1.143 vs 1.289; 0.853 vs 1.037). MSTL is not a reversal: the same ETS(A,N,N)-trend MSTL also lost on the default household (1.401 vs 1.289); only the AutoARIMA-trend MSTL did well (1.136), not fitted here (new exercise 5). Directions asserted.
- `## Takeaways` (6 bullets) added.

### 4. Verified by running
- Whole chapter extracted to `/tmp/15-local/run.py`, `log=False`, `TSF_MLFLOW_DIR=/tmp/15-local/ml` (mlruns count unchanged). All chunks and asserts pass; every inline expression evaluated (values above). Tables match the rendered HTML exactly (MASE, MAE, wins, shares, tail).

### 5. Risks for the re-render
- Timings vary per run (ETS 0.12 to 0.14 s/household, XGB 0.08 to 0.24): all quoted from `SECONDS`, no direction depends on them.
- ETS_ANA vs LocalXGB is 2.1 SE: the wording is computed (`xgb_borderline`, `verdict`), but the takeaways phrase "the only one that separates" would read oddly if it fell under 2 SE.
- Asserts that could fail if numbers move: `swaps_all_noise`, MSTL median < weekly median, default household in the top-5 tail, the cross-chapter directions, no non-ETS model clear vs WeeklySN.

### 6. Shared changes requested (not made)
- Book-wide: printed markdown tables are not rendered as tables (add `#| output: asis` to `tbl-` chunks, or a helper). Affects 04, 05 and others too.
- Still wanted: `tsf.evaluation.score_by_series` and a `paired_compare(a, b)` helper (chunk `paired` would move there; ch16 will need the same).
