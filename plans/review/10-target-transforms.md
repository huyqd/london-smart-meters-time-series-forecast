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

## Second pass

### 1. Bugs found and fixed
- `fig-forecasts`: history filter `>= max - 3 days` showed the test day plus 2 days, caption said "three days before it". Now `> max - 4 days` (test day + 3 days).
- Theory: "Trees split on thresholds, so a monotone map of the features does not change splits... regularisation is the exception" mixed features and target. Rewritten: features vs target; affine target map under squared error with LightGBM defaults (`reg_lambda=0`, `min_split_gain=0`, hessian-based `min_child_weight`) is equivariant in exact arithmetic; nonlinear target maps change the loss.
- Results compared only with SN and ETS. Added best ARIMA (ch 05) and best LightGBM (ch 11), both chosen in code as best on cv10 (text says this flatters them). `chapter` column now kept in the tables.
- `WEEKS * 336` replaced by `config.WEEK_LENGTH`; `make_cv` takes optional `params`.

### 2. Claims corrected
- "Log, Box-Cox and Yeo-Johnson [add bias]" -> only when lambda < 1; fitted YJ lambda = -2.56 (`yj_lambda`, asserted < 1). Added the AM-GM/geometric-mean sentence for log1p.
- "Scale-then-difference ... same result up to a constant" -> "up to an affine map".
- "Log-like ... can look worse in kWh" -> "can move in either direction" (here log1p is lowest MAE).
- Intro "any difference ... is due to the transform" -> "to the transform or to noise; we check which".
- Implicit winner: v4-log1p (0.207) is NOT distinguishable from v1 (t = -1.75, 7/10 windows) nor from v3 (t = -1.16).

### 3. Interpretation added
- Interpretation bullets after the seasonality/trend chunk (var ratio 0.96 at lag 48; lag 1 ratio does not imply better 48-step forecast; trend +16% over 10 weeks vs 18% daily SD).
- New subsection "Is the difference larger than the noise?" with chunks `noise` and `tbl-noise` (paired per-window MAE diffs, se, t, wins; refs loaded with `load_forecasts`). Only v5 is distinguishable from v1 (worse, t = +2.36); v2 +1.93, v6 +1.73. v5/v6 vs v2 within noise. v4 vs SN, ETS (t = +1.03), ch 11 LGBM (t = +0.89) not distinguishable; vs ARIMA t = +1.99 (verdict computed, on the edge).
- Ch 11 comparison: text states ch 11 adds rolling means and month, and uses max_depth=6, subsample=0.8, so the gap is not about the transform.
- Bias: sign convention (actual minus forecast) confirmed; log1p +0.0495 (+13% of mean y), YJ +0.1145 (+29%), both positive in 10/10 windows. Actual above forecast: v1 30%, log1p 39%, YJ 46% of half hours (MAE rewards the median). Quintiles: top Q5 log1p +0.502 vs v1 +0.426; Q1 -0.042 vs -0.088.
- New subsection "Two checks: affine maps and the loss" (`affine-check`, `tbl-checks`, unlogged): y*10 reproduces v1 to 2e-08; y-1 changes forecasts (max 0.60 kWh, MAE 0.220, about v3's 0.219), so v3's gap is from the shift (LightGBM binning around zero = labelled hypothesis). LightGBM `objective="l1"`, no transform: MAE 0.210, recovers 84% of log1p's gain, t vs log1p +0.27, mean error +0.0599.
- `## Takeaways` (6 bullets). Exercises: 3 rewritten, new 4 (log1p + L1), renumbered to 6.
- New N keys: yj_lambda, yj_vs_log, c/s_arima, c/s_lgbm11, lgbm11_it, n_beat_sn_single, c_second_it, best_vs_{ets,arima,lgbm11}, bias_*_pct, pos_windows_*, above_*, t_/verdict_/wins_* (13 pairs), distinct_vs_v1, diff_lo/hi, q1_/q5_*, scale_maxdiff, shift_*, l1_*, t_l1_*, l1_share_gain.

### 4. Verified by running
- Whole chapter (all chunks plus all 112 inline expressions) run with LOG=False against `/tmp/10-target-transforms/ml/mlflow.db` (TSF_MLFLOW_DIR). Tables match the rendered page exactly; all asserts pass. Extra fits about 10 s.

### 5. Not verified / risks
- Not rendered in Quarto. Asserts guard every direction in the text (no transform clearly better than none, diff variants worse, SN/ETS/ch 11 gaps not distinguishable, n_beat_sn_cv == 2, bias signs, quintile order, L1 share > 50%). A changed ch 05/11/04 run would fail loudly rather than silently.
- ARIMA verdict t = +1.99 sits on the 2 SE line; text uses the computed verdict only.
- The zero-binning explanation of the shift effect is a hypothesis, labelled as such.
- Polars `qcut` deprecation warning (harmless).

### 6. Shared changes requested
- None. (A shared `paired_window_test` helper in `tsf.evaluation` would avoid each chapter re-writing the noise chunk.)
