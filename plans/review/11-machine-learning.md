# Review note: chapter 11 (machine learning)

## 1. Files
- Written: `chapters/11-machine-learning.qmd`, this note. Replaces `10.time-series-ml.ipynb` (not deleted).
- Dropped from the notebook: Ridge/Lasso/RidgeCV/LassoCV and LocalStandardScaler cells, LightGBMCV, fitted-value plots, the many near-duplicate cells, hand-written conclusion text. No old numbers reused.

## 2. Variants logged (11 per protocol, 22 runs; both `single-h48` and `single-h48-cv10`)
Chapter `11-machine-learning`; train window 10 weeks; lags [1,2,48,336]; recursive. One `run_variants` call per family.
- `ml-linear` LinearRegression: v1-lags, v2-lags-rolling, v3-lags-rolling-calendar, v4-lags-rolling-calendar-temp (cheap, <1 s each)
- `ml-tree` DecisionTree (depth 8) and RandomForest (100 trees, depth 10, n_jobs=-1): v4 only (RF is the slowest, est. 20 to 60 s for 10 windows)
- `ml-boosting` LightGBM (200 trees): v1 to v4; XGBoost (200 trees): v4 only (each a few seconds)
- Cumulative feature sets: lags; +rolling means; +calendar (half hour of day, weekday, month); +temperature (observed, "perfect weather forecast" assumption, stated in text).

## 3. Estimated render time
About 2 to 4 minutes. Slowest chunk: `variants` (RandomForest, cv10). SHAP chunk is a few seconds.

## 4. Verified
- Extracted all 17 python chunks and ran them end to end on a slice (3 CV windows instead of 10, tiny trees via string replace, log=False, `tracking.latest_runs` monkeypatched with scores plus fake baseline rows). All chunks ran, including SHAP, residual figure and Ljung-Box; all 40-odd inline `{python}` expressions evaluated.
- No em dashes, labels unique, fig-/tbl- prefixes OK.
- Checked: polars date features need `weekday` (not `dayofweek`), and the half hour of day is a custom function. Manual `fit` + `predict(h, X_df=...)` equals `cross_validation` exactly (diff 0 on smoke slice, quoted as `N['xdf_diff']`).
- Not verified: real MLflow reading (my runs are not logged), real timings, full 10-window numbers.

## 5. Claims awaiting results (to write in Takeaways)
- Best variant and whether it beats weekly seasonal naive / ETS / best ARIMA / best regression: `N['best_model']`, `N['best_iter']`, `N['best_vs_sn']`, `N['c_ets']`, `N['n_beat_sn']`, table `tbl-results-cv10` rows for 05/06.
- Do features help? Linear and LightGBM: `N['LR_steps']`, `N['LGBM_steps']`, `tbl-feature-progression`; does temperature help (v3 to v4 step)? Compare with chapter 06's temperature finding.
- Learner ranking at v4 and the bias/variance story (tree vs forest vs boosting): `N['learner_order']`, `N['rf_vs_dt']`, `N['tree_vs_lr']`, `N['lgbm_vs_rf']`. Only say "trees cannot extrapolate matters here" if linear beats trees AND there is evidence of a level shift; the chapter does not test it on the data (toy figure only).
- Single-day vs 10-window ranking agreement: `N['s_vs_c_rank_same']`, `tbl-results-single`.
- SHAP: `N['shap_top']`, `N['shap_top_share']`, `fig-shap`.
- Residuals of best: `N['resid_acf1']`, `N['resid_acf48']`, `N['lb_fail']`.
- Cost: `N['secs']`, `N['total_seconds']`.

## 6. Shared changes wanted
- None required. Possible: a `tsf.cvrun` option to take several families in one call (I loop over families). No sktime used.

## 7. Risks
- LightGBM/XGBoost with `n_jobs=-1` may slow if another render runs concurrently, inflating fit_seconds.
- Residual figure uses 480 recursive out-of-sample errors (10 days joined); `acorr_ljungbox` lag 96 needs more than 96 points (fine at 480).
- Results helper assumes `05-arima` and `06-regression` have logged runs; if absent they are skipped silently. Baseline iterations `v1-daily-s48`, `v2-weekly-s336` and ETS `v4-ana-s48` are required by `get(...)` and will raise if missing.
- `best_of` for 05/06 picks the lowest MAE row per protocol (may differ between protocols).
- Hard-coded in text: "eleven variants, 22 runs", "480 half hours", 2,000 SHAP rows; these are fixed by the plan or protocol.

## Second pass (interpretation)

1. **Bugs found and fixed**
- Training-window text was wrong: the frame is cut once, so only the first origin has exactly 10 weeks; later windows get up to 9 extra days. Also 383 warm-up rows (336 for v1) are dropped. Text now computed (`train_rows`, `extra_days_last`, `warmup`, `warmup_v1`). No effect on numbers.
- `BEST_SET` named the richest set (v4), not the best (v3): renamed `RICHEST_SET` everywhere.
- `s_vs_c_rank_same` compared model name only and printed a raw `True`: now `s_same_winner` (model and iteration) with computed wording.
- `fig-forecast-day` caption said "best linear variant": it is LR on v4 (LR's best is v2). Caption fixed; asserts the naive wins that day.
- SHAP: added an assert that the explained model is the overall best (LightGBM v3); it was, but nothing guaranteed it.
- Moved the SHAP assert after `shap_last` is set (my own bug, caught by running).
2. **Claims corrected**
- "Eleven variants ... 22 logged runs", "480 half hours", "2,000 rows", "10 windows": now `N['n_variants']`, `N['n_logged']`, `N['n_windows']`, `N['shap_n']`; captions guarded by asserts (`len(resid) == 480`, `N_SHAP`), theory hyperparameters guarded by asserts on `MODELS`.
- "This is a reason the linear model benefits less from calendar features" -> labelled hypothesis; results test the direction (LR calendar +1.6 SE, not distinguishable; LGBM -4.6 SE, 10/10 windows).
- "Why trees cannot extrapolate, and why it matters here" -> "and when it matters"; new check shows 0 of 480 test half hours above the training max (test max 2.88, train max 3.33; test-day means 0.32 to 0.46 vs train mean 0.36). Extrapolation kept as general theory only.
- "Single-day and 10-window winners same model: True" -> same winner, but the single day disagrees on beating the naive (naive 0.159, 0 of 11 ML runs beat it; that day is the naive's easiest of 10).
- Exercise 4 assumed a temperature gain; reworded (there is none).
3. **Interpretation added**
- New section "Is a difference larger than its noise?" with chunk `noise` (per-window MAE, paired diff, SE, verdict) and `tbl-noise` (14 comparisons). References read via `load_forecasts` (progress bar disabled, `warning: false`).
- New chunks `feature-noise`, `learner-noise`, `extrapolation-check`; SHAP and residual interpretation; `## Takeaways` (6 bullets).
- New N keys: `noise`, `n_ml_beat_sn_2se(_txt)`, `sn_last_rank`, `s_same_winner`, `s_n_beat_sn`, `c_arima`, `arima_iter`, `fit_best/ets/arima`, `LR_/LGBM_rolling|calendar|temp`, `temp_note`, `lv`, `lv_n_noise`, `dt_worst/median`, `rf_worst`, `lgbm4_worst`, `v4_below_sn(_2se)`, `ext_*`, `pred_max(_all)`, `y_max_test`, `shap_n/n_feat/top1_share/last/rho/rolling_share/hh_range`, `resid_acf2/3`, `acf_band`, `acf_out`, `resid_bias_pct`, `under_word`.
4. **Verified by running** (all 22 chunks plus every inline expression in document order, `/tmp/11-machine-learning/simulate.py`, TSF_MLFLOW_DIR copy, log=False; 0 inline errors)
- Best LightGBM v3 0.196 vs ETS 0.197: diff -0.001, -0.1 SE; vs ARIMA 0.187: +0.009, +1.5 SE; vs weekly naive 0.222: -0.026, -1.6 SE (6/10 windows). All not distinguishable. 3 of 11 runs below the naive, none by 2 SE.
- Features: LR rolling -7.0 SE (10/10); LGBM calendar -4.6 SE (10/10); LGBM temperature +5.3%, +2.0 SE (worse in 8/10, borderline); LR temperature +0.9 SE.
- Learners at v4: 4 of 5 comparisons within noise; LGBM v4 vs LR v4 -2.3 SE. DT worst window 0.84 vs median 0.21.
- SHAP (LightGBM v3, 10 features, 2,000 rows): lag1, half_hour, lag48 = 77% (lag1 51%, rho 0.94); rolling means 9%; least: rolling48, weekday, month.
- Residuals: ACF 0.50/0.20/0.08 at lags 1-3, outside band at 1, 2, 41; lag 48 -0.06; Ljung-Box p < 1e-17 at 10/48/96; mean error +0.033 kWh (9% of mean load, under-forecast). Largest forecast 1.93 vs actual 2.88.
5. **Risks for the re-render**
- LGBM temperature step is at +2.02 SE: verdict can flip to "not distinguishable"; text is computed (`temp_note`) so it stays true.
- Asserts fail loudly if: best is no longer level with ETS/ARIMA, calendar stops being LGBM's largest/clearly helpful step, temperature becomes "lower", SHAP top two change from lag1/half_hour or month leaves the bottom three, residual lag 48 leaves the band or bias sign flips, any test value exceeds the training max, single-day winner is not the weekly naive.
- Fit seconds vary run to run (42 s rendered vs 45 to 61 s in my runs); the "slowest variant" name can change.
- `noise` downloads three artifacts from `mlruns/`; requires the 03/04/05 runs to have `forecasts.parquet`.
6. **Shared changes requested**: none. A shared `tsf` helper for the paired per-window noise check would avoid each chapter re-implementing it.
