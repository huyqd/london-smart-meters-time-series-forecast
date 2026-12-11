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
