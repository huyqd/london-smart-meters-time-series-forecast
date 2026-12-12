# Review note: appendices A, B, C and glossary

## 1. Files written, notebooks replaced (not deleted)
- `appendix/a-forecast-scoring.qmd` replaces `supplements/forecast-scoring.ipynb`.
- `appendix/b-conformal-prediction.qmd` replaces `supplements/conformal-prediction.ipynb`.
- `appendix/c-conformal-under-shift.qmd` replaces `supplements/conformal-prediction-under-distribution-shift.ipynb`.
- `appendix/glossary.qmd`: 66 terms in alphabetical order, each with a definition and the chapter/appendix that introduces it, checked against chapters 00 to 15.

## 2. Logging and runtime
- Nothing is logged to MLflow (synthetic data, as agreed). No `TSF_MLFLOW_DIR` needed.
- Measured: all chunks of each appendix run in a scratch script in 4.6 s (A), 7.3 s (B) and 9.6 s (C) of wall time, with `OMP_NUM_THREADS=2`.
- Dependencies: numpy, scipy, pandas, polars, plotly, scikit-learn, utilsforecast. **jax and xgboost are no longer used**. jax was used only by these two notebooks, so it can come out of `pyproject.toml` once they are deleted (unless chapter 19 needs it).

## 3. Main results (all computed in the chunks, quoted from `N`)
- A: the closed-form CRPS matches the integral; WIS = 2 x quantile score; CRPS = 2 x integrated pinball; `interval_score` matches `utilsforecast.winkler_score` and `coverage` (all asserted to 1e-6). Propriety simulation: log score, CRPS and 80% interval score are lowest at the honest spread s = 1.00; the linear score is lowest at the narrowest spread tried (0.20). Four forecasters: flipped is marginally but not probabilistically calibrated, unfocused the reverse (gap 0.026 against a DKW noise bound of 0.0096). Climatological vs ideal 80% intervals: about the same coverage, 1.41 times as wide, higher Winkler score.
- B: rank argument with n = 19 covers 0.899 (theory 0.90) against 0.860 for the naive quantile; coverage given one training set follows Beta(18, 2), 5 to 95% range 0.77 to 0.98. In-sample random forest residuals: 47% coverage for a nominal 90%; split conformal: 89.7%. Split conformal over 2,000 datasets (misspecified line): 0.902. Randomised p-value with tied scores: 0.900, against 0.935 deterministic. Adaptive scores: absolute residual covers 99.9% (quiet) and 74.6% (noisy); studentized 94%/83%; CQR 93%/85%. Full conformal is narrower than split at n = 20. LAC and APS sets cover 0.90.
- C: covariate shift with constant noise is harmless (0.899 unweighted); with heteroscedastic noise unweighted covers 0.758, oracle weights 0.921, classifier-estimated weights 0.926 (effective size about 39 of 200; 3.4% infinite intervals). Noise doubling at step 500: all-past calibration covers 0.664 in the next 200 steps, 100-step window 0.841, decaying weights 0.820. ACI (eta 0.01) gives 0.895 overall against 0.812 fixed, and its bound on the miss rate (0.096) held in all 100 replications (max gap 0.008); alpha_t stayed in [-eta, 1 + eta].

## 4. Claims and bugs in the old notebooks that did not hold
- Scoring: PIT dispersion labels swapped in the code ("underdispersed (too wide)"). Corrected: too narrow = underdispersed = U shape, Var > 1/12; too wide = overdispersed = hump, Var < 1/12. The unfocused forecaster's property was "inferred"; now verified by simulation.
- Conformal: coverage checked on one training set and reported above the theoretical upper bound (0.947 > 0.920): the bound is marginal over training sets (now shown with the Beta distribution). The randomised-coverage check printed 0.0000 because one random key was reused for every draw. Classification coverage of 0.446 and 0.845 came from test data drawn from a second, unseeded `make_classification` call (a different distribution). Simulated data used unseeded `np.random`.
- Shift: the covariate-shift demo used a correct model with constant noise, so the unweighted interval did not undercover (0.918); the weighted quantile put weight 1 on the test point instead of w(x). ACI added Y_t to the calibration window before forecasting it (leak) and clipped alpha_t to [0.001, 0.999].

## 5. Verified by running; risks for the render
- Every chunk of the three appendices was extracted and run (plots to JSON, no display); all asserts passed; every inline `N[...]` key is set before use; labels unique; no em or en dashes.
- Risk: the asserts encode directions on simulated data with a fixed seed (`config.SEED`); they will only trip if the seed or library random streams change. The tightest margin is the Appendix A unfocused-vs-DKW check (0.026 vs 0.0096) and B's split mean coverage within 0.01 of 0.90 (it is 0.902).
- `HistGradientBoostingRegressor` took 50 s on the loaded machine because of OpenMP threads; replaced by the single-threaded `GradientBoostingRegressor` (0.2 s per fit).
- Glossary cites chapters 17, 18 and 24 only where the term is used there, without assuming their content.

## 6. Shared changes requested (not made)
- Add to `_quarto.yml` under `book: appendices:` the four files `appendix/a-forecast-scoring.qmd`, `appendix/b-conformal-prediction.qmd`, `appendix/c-conformal-under-shift.qmd`, `appendix/glossary.qmd`.
- Consider removing `jax` from `pyproject.toml` after the supplements are deleted (see section 2).
- The preface says intervals are scored by coverage only; it could also mention the Winkler score and point to Appendix A.
