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
