# Review note: chapter 07 (Theta, TBATS, MSTL, Prophet)

1. **Files written**: `chapters/07-statistical-models.qmd`, this note. Replaces `7.time-series-statistical-models.ipynb` (not deleted).
   Chapter 06 does not cover Prophet, so it is covered here (short, two variants). PredictionIntervals/conformal skipped; LinearRegression not needed.

2. **Variants logged** (chapter `07-statistical-models`, protocols `single-h48` and `single-h48-cv10`, all on the latest 8 weeks via `input_size`):
   - family `theta` (`run_statsforecast`, additive decomposition set explicitly): v1-theta-s1, v2-theta-s48, v3-theta-s336, v4-optimized-theta-s48, v5-dynamic-theta-s48, v6-dynamic-optimized-theta-s48, v7-auto-theta-s48. Cost: under 1 s per window each.
   - family `mstl`: v1-mstl-48-ann, v2-mstl-48-336-ann, v3-mstl-48-336-aan-damped, v4-mstl-48-336-autoarima, v5-mstl-48-336-theta. About 0.5 to 1 s per window.
   - family `tbats`: v1-tbats-48, v2-tbats-48-336, v3-tbats-48-336-arma, v4-tbats-48-336-boxcox-shift-arma (custom `ShiftedTBATS`, shift 0.01, Box-Cox on). About 0.5 to 4 s per window.
   - family `prophet` (`run_variants`, own CV loop): v1-prophet-additive, v2-prophet-multiplicative. About 1.5 s per fit.

3. **Estimated render time**: about 2 to 3 minutes. Slowest chunks: TBATS cv10 (4 variants x 11 windows, v4 slowest) and the TBATS timing table (16 week fit, about 3 s). Smoke run of the whole script with 2 windows took 47 s.

4. **Verified by running** (extracted script in `/tmp/07`, `log=False`, `single-h48-cv10` patched to 2 windows): every python chunk up to Results, including all figures, the zero check, SES-with-drift check (max difference 1.3e-15), fit checks (all finite), TBATS residual diagnostics. The Results/numbers chunks were replaced by a stub (nothing in MLflow yet), so `results`, `numbers`, `fig-cost`, `fig-forecasts` best-per-family mapping and all result bullets were **not run** as written. Static checks: unique labels, no em dashes, every inline `N[...]` key is assigned in a chunk.

5. **Claims awaiting results** (coordinator to-do; keys in `N`, tables `tbl-results-*`):
   - Does any variant beat weekly seasonal naive on cv10? `N['n_beat_sn']`, `N['{fam}_best_mae']` vs `N['sn_mae']` (fam = theta, mstl, tbats, prophet).
   - Seasonal adjustment matters for Theta: `v1_theta_mae`, `v2_theta_mae`, `v3_theta_mae`.
   - MSTL: weekly period helps? `mstl1_mae` vs `mstl2_mae`; which trend forecaster wins (table rows v2 to v5). In the 2-window smoke test MSTL with AutoARIMA trend had the lowest MAE (0.209) and Theta s336 0.244, TBATS v1 0.311, Prophet multiplicative 0.267, but that is 2 windows only.
   - TBATS: does ARMA or Box-Cox help? `tb2_mae`, `tb3_mae`, `tb4_mae`. TBATS Ljung-Box strongly rejects (p ~ 1e-22 at 10 lags in smoke); quote `tb_lb10`, `tb_lb48`.
   - Optimised variants: OTM chose theta 2.14, DOTM chose theta 1.0 and AutoTheta chose OTM on the final window (`theta_pars` table, `auto_theta_pick`, `opt_theta`). Whether they beat plain Theta needs the table.
   - Error growth with horizon: `N['horizon_ratio'][fam]` (mean error of last 12 steps over first 12), not yet quoted.
   - Cost: `{fam}_best_s`, `tb2_s`, `tb16_s`; compare with ARIMA v4 fit seconds.
   - Single day vs cv10 ranking: `s_best_it`, `same_best`.
   - Takeaways section deliberately left out.

6. **Shared changes wanted**: none required. A reusable shifted-TBATS or a Prophet `CVVariant` helper in `tsf` could help later chapters. No `sktime` used.
   Findings about libraries: (a) statsforecast `Theta` silently switches `multiplicative` to additive when the window has zeros; (b) `TBATS(use_boxcox=True)` silently disables Box-Cox when the window has zeros (only a warning); in the last 2 cv windows both applied (41 and 40 zeros). Old notebook used period `48*365` for "yearly", which is wrong (17,520) and is not attempted.

7. **Risks**: `ShiftedTBATS` subclass relies on StatsForecast calling `.forecast(...)` (worked in smoke). Prophet cmdstan logging is noisy but silenced. `results` assumes ch03 `v1-daily-s48`/`v2-weekly-s336`, ch04 `v4-ana-s48`, ch05 `v4-sarima-200-011-s48` exist (strict `.iloc[0]` will fail if not). The AutoARIMA criterion shown in the MSTL fit table is not comparable with the ETS criteria. MLflow params contain a list (`season_length`) flattened by `tracking._flatten` (assumed fine). The zeros table text assumes a count, not a mixture, so it reads fine whichever way.

## Second pass

1. **Bugs found and fixed**
   - `theta-params`: the `residual_std` column was wrong. statsforecast adds the seasonal component back to `model_["residuals"]` of deseasonalised fits (v2 "residual" sd 0.447 against data sd 0.451). Column dropped, quirk explained in text, `deseasonalised` column added.
   - `tbats-fit-check`: `missingval="off"` never fired (NaN printed as `nan`), so the text about `off` cells was false. Lambda is now a string column (`off` / value).
   - `fig-horizon`: the caption read the curve as pure horizon effect, but every window starts at midnight, so step = time of day (use rises 7.2 times from steps 1-12 to 37-48). Caption and text fixed; `horizon_ratio` now quoted.
   - `fig-forecasts`: unused `test_ds` removed. `fig-cost` caption ("cheap ... and Theta") was wrong (MSTL v1, TBATS v1 are cheaper than Theta); now asserted: baselines cheapest, ARIMA most expensive.
2. **Claims corrected**
   - "Theta ... hard to beat as a baseline" -> "a common benchmark": every Theta is above weekly SN in mean MAE (best 0.256 vs 0.222).
   - "TBATS fit time rises quickly with the window" -> fit time not proportional (0.6 s to 2.8 s from 2 to 16 weeks, weekly harmonics 3/1/5/1).
   - TBATS "tries trend, damping and ARMA combinations by AIC" -> only ARMA vs no ARMA is compared here (trend fixed); orders from `auto_arima` on errors.
   - Zeros: "only 0 windows" wording rewritten; both library claims now quoted precisely and demonstrated by a new `zeros-repro` chunk (Theta: switch when `min(y) <= 0` or a multiplicative index < 0.01, only if decomposing, no warning; TBATS: `UserWarning` "Data contains zero or negative values, disabling Box-Cox transformation.", `BoxCox_lambda=None`). Verified in source of statsforecast 2.1.1 (`theta.py` l.486-494, `tbats.py` l.824-828).
   - MSTL caption "daily component carries most of the variation" -> "largest swings" (assert).
   - Ljung-Box caption "p-values somewhat optimistic" -> reducing df would make them smaller still.
   - Prophet "an unusual last day does not move the forecast" -> "barely moves".
3. **Interpretation added**: paired noise chunk `tbl-noise` (13 comparisons from logged forecasts), new `tbl-mstl-trend` (SES vs AutoARIMA trend forecasts per window), rewritten Results bullets, horizon bullets, TBATS residual bullets, `## Takeaways` (6 bullets, guarded by `takeaway-checks` asserts). New N keys: `nz_*`, `nz_*_txt`, `n_sn_distinct`, `n_fam_beat_sn`, `mstl_ref_summary`, `mstl_sn_comment`, `mstl_cost_ratio`, `arima_s`, `ets_s`, `mstl_flat_spread`, `theta_s48_spread`, `prophet_gap`, `tb1_mae`, `tb4_worst_mae`, `tb4_worst_max_hat`, `tb4_median`, `tb3_median`, `y_max_test`, `s_n_beat_sn`, `s_best_cv_rank`, `ses_gap`, `arima48_gap`, `arima_move`, `mstl_arima_order`, `horizon_txt`, `level_ratio`, `tb_acf*`, `tb_k336`, `tbats_warning`, `sf_version`, `dotm_theta`, `theta_v2_res_sd`.
   - Key noise results (mean diff, t): MSTL v4 vs ARIMA +0.008 (1.7 SE, ARIMA better in 8/10): not distinguishable; vs ETS -0.001 (0.2): not distinguishable; vs weekly SN -0.026 (1.5): not distinguishable. No family-best run is clearly better than weekly SN; best TBATS is clearly worse (2.6 SE). Clear effects: AutoARIMA vs SES trend in MSTL (3.9), weekly period in MSTL (2.2), Theta deseasonalisation (5.1), TBATS ARMA errors (2.5). Not distinguishable: Theta weekly vs daily (0.9), TBATS weekly (1.8, worse), TBATS Box-Cox (0.7; one window MAE 1.44 with a 5.2 kWh forecast spike, median 0.233 vs 0.235).
4. **Verified by running**: whole chapter extracted to `/tmp/07-statistical-models/run.py` (logging off, `TSF_MLFLOW_DIR` scratch copy), all 28 chunks and all 146 inline expressions, exit 0, about 2 minutes; `mlruns/` file count unchanged (290). Values match the rendered tables (cv10 and single tables identical). LB p = 3.6e-22 / 6.1e-14, acf lag1 0.05, max(1..10) 0.11, band 0.04.
5. **Risks for the re-render**: asserts will fail loudly if (a) MSTL v4 stops being the only run below SN, (b) a family-best run becomes clearly better than SN, (c) MSTL trend/Theta-adjustment effects drop below 2 SE, (d) TBATS v1 stops being best TBATS, (e) the Box-Cox spike window disappears. Close-call wordings (vs ARIMA at 1.7 SE, MSTL weekly at 2.2 SE, TBATS ARMA at 2.5 SE) are computed, not asserted. `tbl-mstl-trend` adds 20 MSTL fits (about 10 s). Timing numbers vary run to run.
6. **Shared changes requested (not made)**: a `tsf.evaluation.paired_window_check(run_a, run_b)` helper would remove the copy of this chunk in other chapters.
