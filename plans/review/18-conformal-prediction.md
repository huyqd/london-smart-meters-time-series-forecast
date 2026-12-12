# 18-conformal-prediction: review note

1. **Files.** `chapters/18-conformal-prediction.qmd` (new), this note. Replaces `16.2.time-series-probabilistic-forecast.ipynb` (not deleted). Appendices B/C and chapter 17 are mentioned in text only (no cross-ref links, so nothing breaks if they are missing).

2. **Variants** (family `conformal`, both `single-h48` and `single-h48-cv10`, 15 per protocol, 30 runs):
   - SeasonalNaive (weekly, s336): `v1-sn336-k10`, `v2-sn336-k20`, `v3-sn336-k50`, `v4-sn336-k100`, `v5-sn336-k200`, `v6-sn336-aci-k20`.
   - ETS (ANA, s48, full history, so its point forecasts match `04/v4-ana-s48`; checked by an assert): `v1-ana-s48-k10`, `v2-...-k20`, `v3-...-k50`, `v4-ana-s48-aci-k20`.
   - LightGBM (mlforecast, ch11 `v3` features and hyperparameters, sliding 10-week window, `n_jobs=2`): `v1-lgbm-k10`, `v2-k20`, `v3-k50`, `v4-lgbm-aci-k20`, `v5-lgbm-mlf-pi-k50` (mlforecast `PredictionIntervals`).
   - Main setting K=50, fixed before seeing scores. ACI: gamma=0.01, per step, 30 days of burn-in.
   - **Measured runtime of the full chapter: 183 s** (threads capped at 2, machine heavily loaded). Rolling CVs take 131 s (60 ETS fits at about 1.9 s each, 60 LightGBM fits at 0.33 s, 210 seasonal naive fits), the mlforecast PI run 31 s, the library checks about 10 s.
   - Cost choice: statsforecast `ConformalIntervals` refits K times per forecast, so a 10-window ETS evaluation would take about 16 min at K=50 and 31 min at K=100 (the old notebook's value). The chapter instead runs one rolling CV over K+10 origins and builds the intervals from it. **This is exact**: it matches `ConformalIntervals` to 4e-15 (seasonal naive K=50, ETS K=3; asserted). `fit_seconds` = per-fit time x (K + windows).

3. **Main results (cv10, K=50, paired per-window checks):**
   - Conformal beats the model-based intervals of the same model on Winkler score at both levels, with the same point forecasts. ETS: w80 0.984 vs 1.316 (-25%, t=-8.3); w95 1.643 vs 2.556 (-36%). SeasonalNaive: w80 1.243 vs 1.647 (-25%, t=-7.3); w95 -38%. Coverage differences are within noise, except SN at 95% (+0.048, t=2.8).
   - Coverage vs target: ETS 0.777 / 0.912 (95% is 2.5 SE below), SN 0.840 / 0.946, LightGBM 0.865 (above target, t=4) / 0.931. All within 0.065 of target. Per-window 80% coverage ranges from 0.67 to 0.88 (ETS).
   - ETS conformal has the lowest w80 of any run in the book (0.984; ARIMA model-based 1.321).
   - ETS vs LightGBM: same MAE (not distinguishable), but ETS conformal w80 is lower (t=-6.0). Interval quality is not decided by MAE.
   - mlforecast PI (refit=False) vs rolling conformal: not distinguishable on any metric.
   - ACI vs its K=20 base: Winkler never distinguishable; coverage +0.01 to +0.02.
   - K sweep: 0 of 8 Winkler differences exceed 2 SE; 5 of 8 coverage differences do (K=10 lower for SN and LightGBM, K=200 lower for SN; max 0.058).
   - Why: the conformal half-width follows the time of day (0.03 to 0.73 kWh, peak 10:00), while the ETS model-based half-width is flat at 0.33 kWh. Labelled as a hypothesis.
   - Exchangeability fails: lag-1 autocorrelation of SN daily MAE is 0.45 (band 0.14); SN error level 0.125 in Aug to Nov vs 0.232 / 0.222 in the recent / test days. Path coverage: 0 of 10 days fully inside the 80% band. Lower bounds below 0: 19% conformal vs 62% model-based.
   - Chapter 17 runs were absent in the scratch store. Handled with conditional text, and its best `winkler_80` row appears automatically when it exists.

4. **Library surprises / old-notebook claims:**
   - statsforecast and mlforecast `conformal_distribution` take the linear-interpolation quantile of {-s, +s}, i.e. no (K+1) finite-sample correction. It is about one rank less conservative than the textbook rule, and returns a finite 95% interval even with K<19, where the textbook rule says infinite. Shown in `tbl-ranks`.
   - **mlforecast `PredictionIntervals` calibrates with `cross_validation(refit=False)`**: one model trained before the calibration block forecasts all K windows. Read in the 1.1 source and reproduced exactly in the chapter (asserted, 2e-16). The calibration model also needs `h*K+1` rows inside the training frame.
   - The old notebook claimed "exchangeability fine for electricity" and "finite-sample guarantee". Both are false here, and the chapter shows why. Its K=100 is unaffordable through the library route for ETS.

5. **Verified by running** (scratch store, logging on): every chunk, plus every inline expression evaluated (no errors). Asserts that could trip on a re-render:
   - library and mlforecast equivalence (1e-8);
   - native SN/ETS metrics match the logged 03/04 runs (1e-6);
   - conformal Winkler beats model-based (t <= -4, safe);
   - ACI never clearly lower;
   - the ETS model-based width is flat (<5%);
   - older SN errors are smaller.
   - Slowest chunk: `rolling-cv` (about 130 s).

6. **Shared changes requested:** none required. Optional: a `tsf.evaluation.window_interval_scores` helper (per-window coverage and Winkler) would avoid re-implementing it in chapters 17, 18 and 24.
