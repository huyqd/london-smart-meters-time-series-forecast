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
