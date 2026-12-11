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
