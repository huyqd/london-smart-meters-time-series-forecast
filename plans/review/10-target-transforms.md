# Review note: chapters/10-target-transforms.qmd

## 1. Files written
- `chapters/10-target-transforms.qmd` (replaces `9.time-series-target-transform.ipynb`, not deleted). `plans/review/10-target-transforms.md`.
- Old notebook only used for the "order of transformations" idea; all text and numbers are new.

## 2. Variants logged (model `LightGBM`, family `ml-boosting`, protocols `single-h48` and `single-h48-cv10`)
Same LGBM (200 trees, lr 0.05, 31 leaves, seed 42), lags [1,2,48,336], half-hour-of-day and weekday features, last 10 weeks before each origin. Only `target_transforms` changes:
- v1-none, v2-diff48, v3-local-standard-scaler, v4-log1p, v5-diff48-then-scaler, v6-log1p-then-diff48, v7-yeo-johnson.
- Cost: about 0.3 s per fit, 7 variants x (1 + 11) fits, roughly 25 to 30 s total.

## 3. Estimated render time
- About 1 minute. Slowest chunk: `variants`.

## 4. Verified by running (log=False)
- All chunks except the MLflow-reading ones (`results`, `tbl-results-*`, `numbers`, `fig-iterations`) ran for real on the full 10-week windows, both protocols (29 s total).
- `results`/`numbers` code was tested with a mock results frame built from the run's own scores (all N keys compute; all 76 inline expressions evaluate). Not tested against real MLflow data.
- No em dashes; labels unique; `fig-`/`tbl-` prefixes used.
- Not verified: actual render in Quarto, MLflow logging, the `qcut` deprecation warning (polars 2.2, harmless).

## 5. Claims awaiting results (to write in Takeaways)
Keys are `N[...]` from the `numbers` chunk or `tbl-bias`.
- Which transform wins on 10 windows and by how much vs v1: `c_best_it`, `c{i}_vs_v1`, `c_best_mae`. Smoke test (1 window) hinted that scaler and log1p beat none and diff48 is worse, but this is one window only; do not quote.
- Whether differencing helps or hurts: `c2_vs_v1`, `c5_vs_v1`, `c6_vs_v1`, plus `var_ratio_d1/d48/d336` (differencing at lag 48 may add variance when ratio > 1).
- Order matters: v5 vs v2, and v6 vs v4/v2 (`c5_mae`, `c6_mae`).
- Jensen bias: `bias_log1p`, `bias_yj`, `bias_none`, `bias_diff48`, `bias_std` and `tbl-bias` (in the smoke test log1p and Yeo-Johnson had positive mean error of +13% and +29% of mean y, meaning forecasts too low; not yet confirmed). `jensen_pct` is the data-only version.
- Affine scaling vs trees: v3 vs v1 (`c3_vs_v1`). The text says only that a monotone map does not change possible splits; any gap needs a separate explanation, not given.
- Does any variant beat the weekly seasonal naive and ETS: `n_beat_sn_cv`, `c_sn`, `c_ets`.
- Seasonality/trend answers: `r2_day_only`, `r2_profile`, `trend_per_week`, `trend_total_pct`, `daily_sd_pct`, to judge "model seasonality directly" and "no detrending needed".
- Single day vs 10 windows ranking flip: `s_best_it` vs `c_best_it`.
- `fig-error-by-level`: whether log1p shifts errors at the high quantiles (read from the figure).

## 6. Shared changes wanted, not made
- None required. No sktime. Date features are polars-expression callables (`half_hour`, `weekday`) defined in the chapter because built-in string names do not give half-hour of day.

## 7. Risks
- `GlobalSklearnTransformer(PowerTransformer())` clips nothing: Yeo-Johnson inverse of extreme forecasts could produce odd values (ran fine on test).
- `LocalStandardScaler`/`LocalMinMaxScaler` with one series are global affine maps; text says so.
- Chapter has no Takeaways section (per brief). Intro statement "Differences([48, 1]) applies lag 48 then 1" is accurate in code (listed order); the math paragraph describes `[1, 48]` as lag 1 first, which also matches.
- `results` assumes `03-baselines` `v1-daily-s48`/`v2-weekly-s336` and `04` `v4-ana-s48` exist in both protocols.
