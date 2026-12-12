# Review note: chapter 13 (ensembles)

## 1. Files written
- `chapters/13-ensembles.qmd` (replaces `12.time-series-ensemble.ipynb`, not deleted). Whole narrative is new (the notebook had no prose).
- No shared files touched. No sktime.

## 2. Variants logged (family `ensemble`, chapter `13-ensembles`, no refits)
Members: lowest-MAE run per family on `single-h48-cv10` among chapters < 13 (families from `tracking.FAMILIES` minus ensemble/probabilistic/conformal/bayesian), chosen by code. Ensembles are combined from the members' `forecasts.parquet`.
| model | iteration | protocols |
|---|---|---|
| Mean | v1-mean | cv10, single |
| Median | v2-median | cv10, single |
| InverseErrorWeights | v3-inverse-error-weights | cv10 only |
| TrimmedMean (0.2) | v4-trimmed-mean | cv10, single |
| BestK (k=3) | v5-best-k | cv10 only |
| StackingNNLS | v6-stacking-nnls | cv10 only |
Weighted rules use expanding windows (window 1 = equal weights). `fit_seconds` = sum of member fit seconds + combine time. Cost: under a second.

## 3. Render time
Seconds (MLflow reads, tiny numpy). Slowest chunk: `variance-demo` (simulation) or artifact downloads, a few seconds.

## 4. Verified
- All chunks run end to end on a throwaway MLflow in /tmp (real forecasts of chapters 03, 04, 05, 06 copied in; real DB only read, no write). Selection, join, leakage test (weights for windows 1-6 unchanged when y is altered from window 6), all six rules, scoring, logging (to the /tmp DB only), results tables, numbers chunk, within-family chunk, figures built.
- Every inline `N['key']` exists after the numbers chunk. No em dashes. Unique chunk labels.
- Not verified: the path with a machine learning member (chapter 11 had no runs yet; message path printed correctly) and the `READY=False` path (written to degrade: `Numbers` returns NaN for missing keys, chunks guarded). Plotly figures not viewed.

## 5. Claims awaiting results (coordinator to-do; all numbers in `N`)
- Does the equal-weight mean beat the best member? `gain_mean` (positive = better), `mean_mae` vs `best_member_mae`, `mean_wins` of `n_windows`. On the smoke test (4 members, no ML) the mean was 1.3% worse than the best member (ARIMA), the median tied it, i.e. the "combination puzzle" cannot be assumed; say what the real numbers show.
- Mean never worse than average member: `gain_mean_vs_avg` (asserted in code).
- Learned weights vs equal weights: `inv_mae`, `bestk_mae`, `nnls_mae` vs `mean_mae`; and on windows 2-10: `*_late` keys, `tbl-results-late`.
- Diversity: `rho_mean`, `rho_min`, `rho_max`, `var_ratio`; relate to the formula (members are biased, see `tbl-error-stats`).
- Median vs mean vs trimmed (note trimmed = mean when fewer than 5 members): `median_mae`, `trim_mae`.
- Cost: ensemble fit_seconds is dominated by the slowest member (ARIMA ~100 s in smoke test).
- Single day: `single_mean_mae` vs `single_best_member_mae`; ranking differs from cv10 likely.
- Within-family ETS mean: `ets_mean_mae` vs `ets_best_mae`.
- Whether the weekly seasonal naive reference (`sn_mae`) is beaten by the ensemble.
- Possible takeaways to write: when to use equal weights, when stacking is not worth it (nnls weights `weights_nnls_last`), diversity matters more than count.

## 6. Shared changes wanted
- None required. Optional: a `tsf.ensemble` helper (`walk_forward`, `combine`) if later chapters (probabilistic, block7) reuse it; a `tracking.members_by_family(protocol, before_chapter)` helper.

## 7. Risks
- Selection leak: best member per family is picked on the same 10 windows being scored (stated in the text); the ensemble and members are equally flattered.
- Chapter 11 must be rendered before this one; otherwise the ML member is silently absent (a message is printed). Needs at least 3 family winners with matching single-day runs.
- Re-render of this chapter after ML runs appear logs fresh runs; `latest_runs` keeps the newest.
- If a family's best run lacks the full 10 cutoffs the `assert` stops the render (intended).
- Family labels with duplicate model names get a `(family)` suffix; any model name containing a colon or being named like an ensemble rule (Mean, Median...) would clash (unlikely).
- fit_seconds for members may be null in odd runs; handled with `fill_null(0)`.

## Second pass

1. **Bugs found and fixed**
- No further code bugs found (coordinator had already fixed the four `if READY:` figures that ended with a bare `fig`). Selection is correct per family: lowest cv10 MAE per family among chapters < 13; ml-boosting picks LightGBM ch11 (0.1960) over XGBoost ch12 v4 (0.1962), a near tie. 11 members, 3 ML (LightGBM, RandomForest, LinearRegression ml-linear). Ensemble `fit_seconds` 143.6 s = members' sum (ARIMA 103 s, 72%) + under 1 ms combining; text and tables already said so.
2. **Claims corrected**
- "Averaging their forecasts often beats picking one" -> literature claim plus "whether it does on our household is the question" (it does not: 0 of 6 rules beat ARIMA).
- Leak bullet "does not change the comparison between combination rules" -> the leak flatters rules unequally (mean +0.019 kWh MAE on windows 6-10 vs median -0.0003), pointing to the new leak-free check.
- "This is why we pick the best run per family" -> not a guarantee; 5 members do not beat the weekly seasonal naive (RandomForest, ml-linear LR, Prophet, Theta, TBATS), stated in computed text.
- Diversity bullet: different families do not guarantee low correlation (mean rho 0.85).
- Within-family "errors expected to be highly correlated" -> measured: 1.00 (ETS v4 and v6), mean 0.198 vs best 0.197 ("not lower").
- Old flat result bullets replaced by computed-heading bullets (`beat_head`, `robust_head`, `learned_head`, `puzzle_text`, `rmse_dir`).
3. **Interpretation added**
- Members stated explicitly (`members_text`, `ml_members`, `n_weak`, `weak_text`) in new chunk `members-numbers`.
- Diversity: `var_formula` (0.86 vs measured 0.86), `sd_cut` (7%), `formula_head`.
- Results bullets: rank, convexity, robust rules, learned weights, stacking top weight (`nnls_top`), RMSE, baseline (`n_ens_beat_sn` 6/6), cost (`member_seconds`, `slowest_*`, `combine_ms`), single day labelled "unweighted rules only" (`single_n_rules`=3, `single_median_mae`, `single_n_beat_median`=3).
- New `tbl-noise` (paired per-window MAE): Median vs ARIMA +0.0008, SE 0.0027, |t| 0.3 not distinguishable; Mean vs ARIMA +0.0074, |t| 2.1 borderline; Mean vs Median +0.0067, |t| 2.0 borderline; inverse vs mean |t| 1.2, stacking 0.1, best-3 0.0; MSE Mean vs ARIMA |t| 0.5. Keys `*_diff/_se/_t/_v`, `mse_t/v`.
- New `tbl-leak-free` (unlogged): per-family selection on windows 1-5, score 6-10. 3 families change winner (ml-boosting, ml-tree, tbats); best single on 1-5 is still ARIMA v4 (0.204); worst leak-free member TBATS v4 0.489. Mean 0.213 leaky -> 0.232 leak-free (SN on same windows 0.241); median 0.204 -> 0.203, vs best single |t| 0.1. Keys `lf_*`, `lk_*`, `lf_reading`.
- `## Takeaways` (6 bullets): no rule beats best member; correlation caps the gain; prefer median when pool has weak members; learned weights not worth it; cost = sum of members; when to use.
4. **Verified by running** all chunks (LOG=False, figures not shown) against /tmp/13-ensembles/ml/mlflow.db copy; all numbers above are outputs. Inline check: every inline expression evaluated in document order, 0 errors, no NaN. No em dashes, labels unique.
5. **Not verified / risks**
- Not rendered. Mean vs ARIMA (|t| 2.09) and mean vs median (|t| 2.03) sit at the 2-SE threshold: verdict wording is computed, but the takeaway "prefer the median" heading is fixed text (supported also by the leak-free check).
- `combine_ms` is wall-clock and varies per render (0.8 to 1.1 ms seen).
- Leak-free chunk downloads ~66 artifacts (a few seconds); runs without 10 cutoffs are skipped.
- `LOG = True` in the chapter: the coordinator's render logs 6 + 3 new runs (latest_runs keeps newest).
6. **Shared changes requested**: none.
