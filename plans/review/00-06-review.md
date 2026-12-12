# Review of chapters 00 to 06 and index (second pass)

Numbers from `_book/chapters/0[0-5]*.html`, `_freeze/chapters/06-regression/.../html.json` and a scratch MLflow copy
(`TSF_MLFLOW_DIR=/tmp/rev06/ml`, no logging, no render). Paired checks: per-window MAE over the 10 `single-h48-cv10` windows, mean difference against `std/sqrt(10)`.

## Bugs fixed
- 05 Takeaways: "seasonal variants score 0.19 to 0.19" (`.2f`). Now `.3f` (0.187 to 0.191).
- 05 Takeaways: hard-coded "66 to 80 seconds per fit at period 336, about 5 s at 48". The rendered values were 64 and 80. Now `N['w8_s']`, `N['w16_s']`, `N['win8_s']`.
- 04: "best ETS on the single day" was hard-coded to v6. Now `min` over all variants, with an assert that it loses to the weekly SN.
- 06: "same to within X% from hour 4 on" used only the 7-24 block. Now the max over the 7-24 and 25-48 blocks (`N['late_change']`).
- 00: `block7-h48` was described as "50 households". `load_panel()` returns 34. Now computed (`N['panel']`) and shown in the protocol table.
- 01: "Multi-series chapters keep the 42 households under the threshold". They use the 34 from `load_panel()` (they also have to report up to the last day). Now computed.

## Claims corrected (old, then new, then the number that decided it)
- 03 "weekly SN is the best baseline": kept, plus a new noise bullet. Weekly minus daily = -0.042, SE 0.022 (1.9 SE), weekly wins 6 of 10, so the two are **not clearly distinguishable**. Takeaway now says "within about two SE".
- 04 "Over 10 windows the best ETS is better ... Trust the 10-window result": now "has lower errors", plus a noise check (`tbl-noise`). MAE gap vs weekly SN: 1.6 SE, within noise. RMSE gap: 2.5 SE, real. v4 was picked from 8 variants on the same windows.
- 04 "More components (trend, weekly season) made it worse": the undamped trend is worse (2.4 SE) and weekly is worse (7.5 SE), but damped v6 vs v4 is 1.4 SE (within noise). Wording now separates the three.
- 04 practice bullet "strong baseline above the seasonal naive": now "cuts RMSE by 18%, MAE gain within noise".
- 04 "336 states learned from few repeats": now stated as an untested hypothesis (each weekly state is updated 7 times less often than a daily one).
- 05: noise check added. Best ARIMA vs weekly SN: 2.1 SE (8/10 windows). Vs best ETS: 4.5 SE, 10/10, so "narrowly" is small but consistent. v3 vs v4: 2.0 SE. Added that v4 was picked on the same windows.
- 05 "The regression chapter adds temperature, and dynamic regression combines it with ARIMA errors": v7 has no temperature, temperature raised MAE (+3.0%, 3.0 SE) and dynamic regression did not beat SARIMA (6.0 SE). Rewritten.
- 06 (owner's text, voice kept):
  - "Over 10 windows the 16-week regressions beat [the weekly SN]": the gap is 0.9 SE, so now "lower MAE, but within its noise". The window effect v3 to v6 is real (6.6 SE, 10/10).
  - "Against the previous chapter: ... best ETS": the previous chapter is ARIMA. Now "Against the earlier chapters". ETS gap: 1.9 SE (within noise). Best ARIMA: regression 9.5% worse, 6.0 SE, regression wins 1 of 10.
  - Takeaway "ETS from the previous chapter is still ahead": now "seasonal ARIMA clearly ahead, ETS ahead within noise".
  - "the series needs no differencing": this contradicted 05 (`ndiffs` = 1, KPSS rejects). Now "the best ARIMA model needed d=0".
  - Added a `tbl-noise` chunk and a noise bullet, plus asserts on the directions stated in words.
- 01: "every successful model so far used a season of 48" (said before any model exists) is now "statistical models in later chapters". "Temperature explains a large part" is now quantified (r² = 39% at daily level), and the bullet notes that the regression chapter did not gain from it. "Two winters and one summer pair" is now "two summers and parts of three winters". Weekly-vs-daily SN is now flagged "close to its noise".
- 02: "A model that uses recent values can beat any pure seasonal pattern" is softened to "has information a pure seasonal pattern ignores".
- 03: "Smoothing over several past weeks (ETS, ARIMA) removes [the lag-336 term]" was unverified. Now a structural statement.
- 00: "final chapter plots what each iteration bought" (no such chapter): now points to each chapter's results table and to the ensembles chapter. Also "same test window" is now "same evaluation protocols".

## Cross-reference fixes
- 00 table: "local vs global chapters" is now "local forecasting". 01: "local versus global chapters test this" now points to the local forecasting chapter. Table row: forecastability, local forecasting.
- 02: "statistical models chapter" and "a later chapter" now name "the Theta, TBATS and MSTL chapter" (MSTL forecasts the seasonally adjusted series with ETS, Theta and ARIMA). "The baseline and ETS chapters" are no longer described as earlier findings.
- 03: "probabilistic chapters" (none exist) now lists the chapters that report coverage (ETS, ARIMA, dynamic regression, MSTL).
- 04: "chapter 3" (three times) is now "the baselines chapter". The final implication names the regression and the Theta, TBATS and MSTL chapters.
- index: "probabilistic models" removed. Added a learning-path section by part (00 to 15), the protocols and coverage.

## Verified by running (scratch DB, logging off)
- 00 and 01: all chunks ran, the asserts passed and every inline key resolved (`panel` 34, `r2_daily` 39).
- 03, 04, 05, 06: setup, results, numbers and noise chunks ran. Values match the tables above. Asserts pass.
- 02: prose only, not run.

## Risks and requests
- **Chapter numbering:** Quarto numbers 00-data as chapter 1, so file 05 renders as "Chapter 6". Text that says "chapter 06" or "chapter 3" (in 07 to 15) points to the wrong rendered chapter. My files now use chapter names. Requested shared fix: make 00-data unnumbered, or always refer by name.
- 15 says "The next chapter fits one global model": there is no chapter 16 (not my file).
- 05 still hard-codes "0.48" (SN and ETS lag-1 residual ACF) in three places. It matches the rendered 03 and 04 values.
- 06 has a dead line: `N["arima_order"] = ... if False else None`. Harmless, left alone.
- The noise helper (`window_mae`) is now duplicated in 03 to 06. Suggest moving it to `tsf.evaluation`.
- The new noise chunks need `forecasts.parquet` artifacts in `mlruns/` (present now).
