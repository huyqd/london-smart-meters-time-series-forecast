# Review: 16-global-vs-local

## 1. Files
- Wrote `chapters/16-global-vs-local.qmd` and this note. Replaces `15.time-series-glocal-forecast.ipynb` (not deleted).
- Not added to `_quarto.yml` (not my file): the coordinator needs to add the chapter.

## 2. Variants logged (protocol `block7-h48`, family `ml-boosting`, panel `load_panel()`, 34 households)
- XGBoost: `v1-global-raw`, `v2-global-scaled` (LocalStandardScaler, main model fixed before scoring), `v3-global-scaled-id` (34 one-hot id columns), `v4-global-scaled-profile` (static log mean, peak slot, evening share, computed on training rows only), `v5-global-scaled-16w`, `v6-global-scaled-52w`.
- LightGBM: `v7-lgbm-global-scaled`.
- Features, XGBoost params and 8-week window identical to chapter 15's local XGBoost, so the comparison is about pooling.
- **Measured full chapter run: about 13 s** (all chunks, logging to the scratch store). Each global fit takes 0.3 to 1.7 s.

## 3. Main results (MASE, one test day, paired over 34 households)
- Local ETS(A,N,A) (ch 15, 0.853) stays first. Global variants: 0.966 to 1.013; none below local XGBoost (0.953).
- Global vs local XGBoost: not distinguishable for all 7 variants (max |t| 1.4 MASE, 0.5 MAE via `paired_compare`); wins 12 to 17 of 34.
- Global vs local ETS: local ETS better for all 7 (t >= 3.5; global wins 5 to 8 of 34).
- Global vs weekly seasonal naive: 0 of 7 clearly better (t from -1.3 to -0.4).
- Among global variants vs v2: only v5 (16 weeks) is "worse" at t = 2.00 (borderline); scaling (+0.006), id, static descriptors, 52 weeks, LightGBM all not distinguishable.
- Per household: mean gain +0.037 MASE but median |gain| 0.17; 15 households move by more than 0.2. Gain vs typicality (corr of daily profile with the others) Spearman -0.39, p = 0.022 (typical households gain more), but 2 of 9 tests below 0.05, none after Bonferroni: labelled a hypothesis. Size: -0.29, p = 0.095.
- Default household MAC000193 is the 2nd biggest loser from pooling (+0.42) and the 2nd least typical.
- Cost: 0.3 s for one global fit vs 8.1 s for 34 local XGBoost fits (ch 15 timing, other session): about 25 to 28 times less.

## 4. Bugs, surprises, old-notebook claims
- **All 34 panel households are ACORN-D / Affluent**: the old notebook's ACORN static feature carries no information on this panel. Replaced by history-based descriptors; stated in the text.
- Per-series scaling made no measurable difference despite a 27x scale range (verified the scaler really standardises each series in a toy `preprocess`). Hypothesis in text: lag splits already separate households by level.
- **Chapter 15 mislabel (not fixed, not my file):** its local XGBoost `params` say rolling mean "7 days (lag 48)", but `RollingMean(window_size=7)` on lag 48 is 7 consecutive half hours (3.5 h). I kept the same features for comparability and describe them correctly; ch 15's params label (line 217) should be corrected.
- Old notebook used 100 random households from blocks 0 to 7 and hand-typed conclusions; none reused.

## 5. Verified by running / risks
- Extracted every chunk and ran the whole chapter against `/tmp/16-global-vs-local/ml` with logging on, then evaluated every inline expression: all pass. Results are deterministic across 4 runs (seeded, one thread); only fit_seconds vary.
- The chapter reads chapter 15's logged forecasts (`v1-local-lags-rolling`, `v1-ana-s48`, `v2-weekly-s336`) with `load_forecasts`: **chapter 15 must be rendered (logged) before chapter 16**. It asserts they align with the global forecasts (ids, ds, y).
- Asserts that could trip if numbers move: ETS first in the table; no global variant distinguishable from local XGBoost; ETS beats every global variant with t >= 2; every global vs v2 |t| < 2.5 (v5 sits at 2.00); typicality rho negative; default household gains > 0; exactly one atypical (typicality < 0.5) household gains; scale ratio > 20.
- No slow chunks.

## 6. Shared changes requested (not made)
- Add `chapters/16-global-vs-local.qmd` to `_quarto.yml`.
- Fix chapter 15's "7 days (lag 48)" params label, see section 4.
