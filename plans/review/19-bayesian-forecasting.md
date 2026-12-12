# 19-bayesian-forecasting: review note

1. **Files**: `chapters/19-bayesian-forecasting.qmd` (new, full chapter with interpretation and Takeaways), this note. Replaces `16.3.time-series-probabilistic-forecast.ipynb` (not deleted). The notebook's model cell was empty: it used no GP code and had no results. Only its explanations (Bayes' rule, kernel table) were reused.

2. **Variants** (family `bayesian`, both `single-h48` and `single-h48-cv10`, refitted on every window, intervals at `config.LEVELS`):
   - `GaussianProcess` `v1-gp-periodic-2w`: C*ExpSineSquared(P=48 fixed) + White, 2 weeks (cv10 about 2 s).
   - `GaussianProcess` `v2-gp-locper-level-2w`: C*ExpSineSquared*RBF + C*RBF + White, 2 weeks (about 8 s).
   - `GaussianProcess` `v3-gp-locper-level-4w`: same, 4 weeks (44 to 51 s).
   - `BayesianLinearRegression` `v4-blr-fourier-k10-4w`: conjugate Normal-inverse-gamma, intercept + 10 daily Fourier pairs, lambda by evidence per window, Student-t predictive, 4 weeks (0.01 s).
   - **Measured full chapter run** (all chunks, logging to scratch store, 2 BLAS threads, loaded machine): 106 to 113 s wall. Slowest chunk: `variants` (61 to 69 s, mostly v3), then the period profile (about 15 s).

3. **Main results (single-h48-cv10)**:
   - MAE: ARIMA 0.187, BLR v4 0.192, GP v1 0.194, GP v3 0.195, ETS 0.197, GP v2 0.204, weekly SN 0.222. All 4 variants have lower MAE than the weekly SN, but the paired check calls the gap not distinguishable (|t| 1.6 to 1.8). The interval score gain over SN is clearer (Winkler 80% |t| 2.6 and 2.8).
   - ARIMA beats BLR on MAE (|t| = 2.4). BLR and GP against ETS, GP against ARIMA: not distinguishable.
   - Intervals: coverage_80 0.823 to 0.835, coverage_95 0.904 to 0.910 (below nominal). Best Winkler 80% is BLR 1.320 against ETS 1.316 and ARIMA 1.321: none distinguishable.
   - BLR against GP: not distinguishable on MAE and Winkler. v3 (4 weeks) against v1 (2 weeks): not distinguishable, at 21 times the fit time.
   - BLR beats the best ch. 06 regression (v6-static-fourier-16w) at |t| = 4.7, but window (4 vs 16 weeks) and features differ, so the text does not credit the prior.
   - Single day: weekly SN (0.159) is better than every Bayesian variant (best BLR 0.212). v1 and v2 give identical forecasts on that day.
   - Learned hyperparameters: noise sd about 0.30 kWh against a daily amplitude of 0.37; noise is 97 to 98% of the predictive variance. v2 sits at a bound in 8 of 10 windows (level amplitude at its lower bound): the marginal likelihood collapses it toward v1.
   - Calibration by 4-hour block: 80% coverage 0.97 at night, 0.50 in 08:00 to 12:00 (household peak), same pattern for BLR and ARIMA. 68% of the GP's lower 80% bounds are negative. Standardised errors: skewness 1.34. Training residual lag 1 ACF 0.46 (BLR), Ljung-Box p about 1e-69.

4. **Surprises / claims that did not hold**:
   - **The GP optimiser does not find the daily period.** The profile of the marginal likelihood peaks at 48 (next best 96, 19.9 units lower), but free-period fits from starts 30, 40, 60, 80 end at 24.1, 120 (bound), 22.2, 120 (bound), and 10 random restarts also end at 24.1. Two of these fits explain almost everything as noise and still return a forecast. The chapter therefore fixes P = 48 and shows this as a lesson. (In an earlier test on a different two-week window, starts at 30 did reach 48: it is window-dependent.)
   - `predict(return_std=True)` includes the WhiteKernel noise: checked with an assert in the chapter.
   - Fit time grew like n^2.0 to n^2.1 over 1 to 6 weeks, not n^3; the text labels the reason as a hypothesis.
   - Old notebook claims not kept: "Bayesian adapts naturally to non-stationarity", "handles missing data probabilistically", "cost ~hours", the suggested 48 + 336 + RBF kernel (the weekly kernel costs about 134 s for 10 windows on 4 weeks in a scratch test; left as an exercise, not in the chapter).

5. **Verified by running**: every chunk and every inline expression, three full runs against the scratch store `/tmp/19-bayesian-forecasting/ml` (runs logged there only). Render risks:
   - Asserts: `profile_best == 48`, `K_best == 10`, predictive sd >= noise sd, no variant failures. All deterministic on the data, so they should hold.
   - Chapters 17 and 18 were not in the store: the results add their best run by `winkler_80` automatically when present, and print a note otherwise. Their names in the tables come from MLflow; the prose does not name them, so it cannot go stale. If 17/18 have a better Winkler score, `best_ref_w_name` and `w_dir` update automatically.
   - Wording that depends on results is computed (`phrase()`, `sn_head`, `arima_head`, `w_dir`, `cov95_text`, `restart_text`, `free_text`, `single_v1_v2`). "Level with ETS and ARIMA, not better" and the "interchangeable" heading are not computed; both rest on |t| < 2 or ARIMA ahead, and would need a re-read if numbers move a lot.
   - GP optimiser results could differ slightly across BLAS builds (the free-period table in particular).

6. **Shared changes requested**: none required. Optional: a `paired_compare` option for interval scores (the chapter has its own `paired_winkler` helper). No new dependencies; numpyro/pymc would allow a fully Bayesian treatment of hyperparameters but are not essential.
