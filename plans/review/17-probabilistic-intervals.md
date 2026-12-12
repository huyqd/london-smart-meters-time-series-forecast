# 17-probabilistic-intervals: review note

1. **Files**: `chapters/17-probabilistic-intervals.qmd` (new) and this note. It replaces `16.1.time-series-probabilistic-forecast.ipynb`, which is not deleted. The stray `---` from the notebook was not copied.
2. **Variants**: chapter `17-probabilistic-intervals`, family `probabilistic`, each logged under `single-h48` and `single-h48-cv10` (12 runs). Every run logs the shared metrics (with `levels=config.LEVELS`) plus `pinball_q5`, `mean_width_80` and `mean_width_95`. All variants also produce 50% intervals, used for the reliability diagram.
   - `v1-ets-ana-normal` (ETS): AutoETS ANA s48, full history, Gaussian interval. Reproduces 04 `v4-ana-s48` exactly.
   - `v2-sarima-200-011-normal` (ARIMA): 8 weeks. Reproduces 05 `v4` exactly.
   - `v3-sn-weekly-empirical-pooled` / `v4-sn-weekly-empirical-by-halfhour` (SeasonalNaive): weekly SN plus empirical quantiles of the last 16 weeks of weekly differences (these are the SN's true h-step errors), pooled or per half hour.
   - `v5-ets-ana-rescaled-by-halfhour` (ETS): the v1 interval with its half-width scaled by in-sample residual RMS per half hour (16 weeks). Reuses the v1 fit; its fit_seconds include that fit.
   - `v6-lgbm-quantile` (LightGBMQuantile): 7 LightGBM quantile models, lags 48/336 plus lag-48 rolling and seasonal rolling mean/std, half_hour and weekday, 16 weeks, sorted (rearranged). n_jobs=2.
   - **Measured runtime** of the full chapter (scratch script, machine at load 25 to 45): 200 s wall. ARIMA 122 s, ETS 19 s, LightGBM 21 s, plus the recursion check (40 LightGBM fits).
3. **Main results** (single-h48-cv10):
   - Lowest winkler_80: v6 LightGBM quantiles at 0.919, against 1.310 for the best earlier run (04 v6). Also lowest winkler_95 (1.480) and pinball_q5 (0.043). Against ARIMA: winkler_80 t = -14.9, winkler_95 t = -5.2, pinball t = -9.0, all 10/10 windows. Its coverage_80 is 0.744: "consistent with nominal" only because its day-to-day SE is large (0.038).
   - Shaping by time of day is what wins. v5 vs v1, same point forecast: winkler_80 1.316 to 1.029 (t = -9.3). v4 vs v3: 1.644 to 1.270 (t = -7.0).
   - Heteroscedasticity: the ETS errors are 19 times larger in the 8 busy half hours than in the 8 quiet ones (groups fixed from data before the test windows). Constant-width intervals cover 0.50 to 0.60 of busy half hours and 1.00 of quiet ones at 80%. v4 is the most even (0.82 / 0.84).
   - 95% coverage is below nominal for 4 of 6 variants and for 12 of 13 rows in the comparison table.
   - The LightGBM median has MAE 0.177, below the book's best (ARIMA 0.187), but the paired check gives t = -1.99, "not distinguishable". It beats ETS (t = -3.3).
   - 62% (ETS) and 66% (ARIMA) of the 80% lower bounds are negative. Clipping lowers the ETS winkler_80 by 8% and leaves coverage unchanged.
   - Single day: the same winner (v6).
4. **Bugs and surprises**:
   - `statsforecast` 2.1.1 `cross_validation_fitted_values()` raises a TypeError on polars input (boolean mask on a polars Series). Reproduced; the chapter uses a pandas copy for statsforecast.
   - Old notebook: XGBoost quantiles were fitted with `StatsForecast(SklearnModel)` on an `mlf.preprocess` frame, so lag-1 features of the **test** period came from actual values (look-ahead), with `step_size=1` and one window. Not reused. Its MSTL recommendation, "coverage reliability" table and symmetric-interval examples were not reused either.
   - Recursive quantile models (lags 1 and 2) give late-day 80% intervals 3.7 times wider than with lags of 48 or more (coverage 0.69 early, 0.98 late). Shown in `tbl-recursion`.
   - The design effect of coverage is below 1 for the constant-width methods (and v5): their misses repeat at the same clock times every day. The verdict therefore uses max(window SE, binomial SE).
   - The ETS point forecast is not a median: 74% of actual values lie below it (skewed load).
   - The statsforecast ETS interval matches $\sigma\sqrt{1+\alpha^2(h-1)}$ to 1e-16 (asserted). With alpha = 0.006 the width is constant over the day.
5. **Verified**: one full run of every chunk against the scratch store with logging on (`/tmp/17-probabilistic-intervals/ml`), then reruns of everything after `run-variants` from cached frames. Every inline expression evaluates, there are no em dashes, and chunk labels are unique. **Render risks**: asserts in `ets-formula-check`, `adapt-checks`, `results` (reference runs must exist), `tbl-clip` and `takeaway-checks` (v6 best on winkler_80 and pinball, v5>v1 and v4>v3 significant, busy coverage of constant-width methods < 0.7). These all hold by wide margins. Slowest chunk: `run-variants` (ARIMA). The MAE comparison against ARIMA is borderline (t = -1.99); its wording is computed.
6. **Shared changes requested** (not made): add `pinball_q5` (mean pinball over 0.025/0.1/0.5/0.9/0.975 using y_hat as the median) and `mean_width_{80,95}` to `tsf.evaluation.score`, so that all interval chapters log them. The plan's `crps` metric was **not** logged: five quantiles are too coarse to call the result CRPS. Chapter 18 (conformal) should reuse these names. No `sktime` used.
