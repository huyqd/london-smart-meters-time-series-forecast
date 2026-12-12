# Review note: chapter 08 forecastability

## 1. Files
- `chapters/08-forecastability.qmd` (new). Replaces `7.5.time-series-forecastability.ipynb` (code only: one-household AutoARIMA with season 336; none of it reused, no prose existed).
- Note: the old notebook computed no forecastability measures at all; the measures are my design.

## 2. Variants logged
- None. No MLflow logging by design (analysis chapter). `SeasonalNaive` daily (48) and weekly (336) are fitted directly on the 34-household panel with 5 windows via `cross_validation`.

## 3. Estimated render time
- Under 1 minute. Slowest chunks: `measures` (STL 3 times per household on 26 weeks, 34 households) and the `cross_validation` chunk (seconds).

## 4. Verified
- Extracted all python chunks to `/tmp/08-forecastability/run.py` and ran them on 7 households (6 plus the default) with a `__main__` guard: all chunks run, tables print, figures build, all `N` keys exist (about 10 s). Not run on the full 34 panel and not rendered through Quarto.
- No em dashes. No `tsfeatures`, no `sktime`: measures are numpy/scipy/statsmodels (spectral entropy, STL strengths, ACF, in-sample naive error), simple to explain and no multiprocessing.
- Not verified: inline expressions inside Quarto itself; `to_markdown` needs `tabulate` (used in other chapters).

## 5. Claims awaiting results
All current result bullets are generated from `N` (no direction claims). To add after rendering:
- Which measures predict difficulty: `N['corr'][measure]['weekly_mase_5d']`, `..._p` (expected sign negative for forecastability, seasonal strength, acf; positive for entropy, cv, naive_err). `N['n_expected_sign']` / `N['n_expected']`.
- Whether F beats a plain naive error: compare `N['r_forecastability']` vs `N['r_naive_weekly']`.
- Whether the last day is a noisy target: `N['r_last_vs_others']`, and `r_forecastability_last` vs `r_forecastability`.
- Default household placement: `N['default_rank_mase']`, `N['default_rank_f']`, `N['default_mase']`, `N['median_mase']` (smoke test with 7 households showed it ranked as most forecastable by F yet hardest by MASE; check on the full panel, probably a message worth a takeaway).
- Weekly vs daily: `N['n_weekly_better']`, `N['r_weekly_daily']`.
- Spread: `N['mase_min']`, `N['mase_max']`, `N['mase_ratio']`.
- Takeaways section intentionally omitted.

## 6. Shared changes wanted
- None. (A `tsf.summaries` helper for per-household feature tables could be reused later.)

## 7. Risks
- `zero_share` is nearly constant (zeros are rare); correlation could be NaN if constant, ranking code uses `nan_to_num`, but the table sorting by abs could place NaN oddly. Consider dropping the measure if it looks silly.
- Measures are computed on data up to the first cutoff (5 days before the end), STL on last 26 weeks only (includes summer-to-winter change; stated in text).
- `evaluate` from utilsforecast with polars returns `unique_id, cutoff, metric, <models>`; works in the smoke test.
- Correlation columns `acf_48`/`acf_336` and `cv`/`naive_err_daily` were identical in the small smoke test (small n); check they differ on 34.
- "winter/late winter" wording in Limits is a mild assertion (end of data is February); fine.

## Second pass

1. **Bugs found and fixed**
- `zero_share`: 28 of 34 households tied at 0 (only 6 have any zero), so its r_s (0.03) was meaningless. Removed from the measures; the Assumptions bullet now says why (`N['n_zero_series']`).
- `spectral_entropy` and `forecastability` were both in the correlation table although F = 1 - H (identical |r_s| by construction). Entropy stays in the summary table but is excluded from the correlations; 10 measures are tested.
- `acf_48` vs `acf_336` identical in the table: not a bug. Exact values -0.0142 and -0.0136; the two ACFs rank households almost identically (r_s 0.96) and both are near zero. `cv` vs `naive_err_daily` are no longer identical on 34 households (0.08 vs 0.36). Both explained in a result bullet.
- `n_expected_sign` ("9 of 9 measures have the expected sign") was misleading with all |r_s| < 0.2 except two; replaced by counts of p < 0.05 (raw and Bonferroni).
- Checked, not a bug: utilsforecast `mase` builds the scale from data `<= cutoff` per window (`_create_train_with_cutoffs`), so no leak; the text claim is true.
- Table cells render as preformatted text (pipes in `<pre>`), same as chapters 04 and 05. Not changed here (see 6).

2. **Claims corrected**
- "Five days at the end of the data (late winter)" -> "the last five days in the data (2014-02-23 to 2014-02-27, late February 2014)", via `N['first_test_day']`, `N['last_day']`.
- "two years of half-hourly data" -> "between 70 and 112 weeks" (`train_weeks_min/max`); STL window dated 2013-08-25 to 2014-02-22 (`stl_start`).
- "zeros ... lower the in-sample percentage errors" -> zeros make percentage errors undefined.
- "Step 4: one scatter plot" -> "two scatter plots".
- Smoke-test expectation "default is the most forecastable by F" is false on 34: it ranks 11 of 34 by F (top third), 33 of 34 by weekly MASE, 29 by in-sample naive error.

3. **Interpretation added**
- Results bullets rewritten (spread, which measures rank MASE with p and bootstrap CI, multiple testing, F and ACF null results, near-tie explanation, target noise, relMAE contrast, why the targets differ, default household, chapter 15 consistency). New Limits bullet on cell picking. New `## Takeaways` (6 bullets, incl. when to use). Diagnostics bullet on weekly vs daily.
- New N keys: best_lo/hi, second_*, n_measures, bonferroni, n_sig_mase, sig_mase, n_sig_mase_bonf, n_sig_relmae, max_abs_other, p/lo/hi_forecastability, r_acf48, r_acf48_acf336, r_cv_naive_daily, r_*_relmae, p_f_relmae, r_mase_identity, default_rank_naive/relmae, default_f_third, v_* verdicts, expected_false_pos, p_last_vs_others, r_pair_mase/relmae, rel_mase/relmae, ceiling_mase, last_day_panel_mase, ch15_weekly_mase, ch15_match, weekly_majority, first_test_day, train_weeks_min/max, stl_start.
- Noise checks: household bootstrap (2000, seed) CI for every weekly-MASE r_s; p for the relMAE column; Bonferroni; day-to-day mean pairwise r_s and Spearman-Brown reliability of the 5-day mean. Asserts guard: only naive errors significant, F and acf_336 not significant, relMAE |r| > MASE |r| for all measures, default rank by F in top half and by naive error in bottom half.

4. **Verified by running** (all chunks, full 34-household panel, scratch DB copy, nothing logged; about 35 s)
- Weekly MASE 5d: naive_err_daily 0.364 (p 0.034, CI 0.05 to 0.59), naive_err_weekly 0.345 (p 0.046, CI 0.01 to 0.59); all others |r_s| <= 0.19; F -0.03 (p 0.86, CI -0.32 to 0.27); Bonferroni 0.005: none survives.
- relMAE: naive_err_daily 0.86, cv 0.54, acf_336 -0.44, F -0.41 (p 0.017); 6 of 10 p < 0.05. Weekly MASE vs relMAE/naive_err_daily r_s 0.9997 (explains the gap).
- r_last_vs_others 0.18 (p 0.31); pairwise r 0.15, reliability 0.47, ceiling about 0.68; relMAE: 0.46, 0.81.
- Default: rank F 11, MASE 33 (1.40 vs median 1.01), naive 29, relMAE 31. Weekly beats daily on 19 of 34; r weekly/daily 0.41. Last-day panel mean MASE 1.0373 = chapter 15 block7-h48 weekly SN 1.0373.

5. **Not verified / risks**
- Not rendered through Quarto (inline expressions untested in Quarto itself).
- p-values of the two naive errors (0.034, 0.046) sit at the threshold; the asserts and verdict wording follow them, but if data changes the "only the naive errors" assert could fail loudly.
- `crosscheck` reads MLflow (chapter 15, block7-h48, v2-weekly-s336); if missing it prints NaN and "does not match".

6. **Shared changes requested (not made)**
- Tables printed with `print(df.to_markdown())` render as raw text in `<pre>` across chapters (04, 05, 08 checked). Adding `#| output: asis` to table chunks (or a `_quarto.yml`/helper fix) would render real tables; the migration brief's lesson saying they render as tables is wrong.
