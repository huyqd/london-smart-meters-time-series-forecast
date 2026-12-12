# 26-foundation-models-in-practice: review note

## 0. BLOCKER: model weights cannot be downloaded on this machine
- Every weight file (`model.safetensors`, all repos incl. Chronos-3, Timestral, t0-gamma, TiRex-2) is redirected to the Hugging
  Face Xet CDN (`us.aws.cdn.hf.co`), which the corporate Zscaler proxy intercepts with a "Generative AI and ML Applications"
  caution page (HTTP 403 to scripts). Small files (`config.json`, READMEs) download fine. The shared HF cache holds no weights.
- I did not click through or bypass the proxy. Fix: the user acknowledges the Zscaler page in a browser (or downloads the weights
  another approved way) so that `~/.cache/huggingface/hub` gets the five repos in section 2. Chapter 25 is affected identically.
- So **no real numbers exist yet**: the chapter is code-complete and verified end to end with **randomly initialised weights**
  (a private fake cache in `/tmp/26-foundation-models-in-practice/hf`, `HF_HOME` + `HF_HUB_OFFLINE=1`; never the real cache).
  Every interpretation sentence and Takeaway is computed wording from `N`, but a real run plus a reading pass is still required.

## 1. Files
- `chapters/26-foundation-models-in-practice.qmd` (new; no old notebook replaced). This note.

## 2. Variants logged (family `foundation`, chapter `26-foundation-models-in-practice`)
- Covariates, `single-h48-cv10` and `single-h48` (single = last cv10 window, logged with a tenth of the time): Chronos-3-small,
  Timestral-209M, t0-gamma, TiRex-2 x `v1-no-covariates`, `v2-calendar` (weekend/bank-holiday flag), `v3-calendar-temperature`
  (observed temperature = perfect forecast). TiRex-2 is point-only (it returns quantiles 0.1..0.9, no 95% interval).
- Fine-tuning: Chronos-2-small `v1-zero-shot`, `v2-fine-tuned` (150 steps, lr 1e-5, batch 32, ctx 2048, 34 panel households,
  data up to the first cv10 cutoff) on cv10, single and `block7-h48`.
- `block7-h48`: the four models `v1-no-covariates` (last window of the probe runs).
- Unlogged (labelled in text): probe series (34 households + 9 aggregates: total + 8 random groups of 5, seed 42) x 10 cv10
  windows for 6 foundation runs, ETS(A,N,A) 8-week window and weekly SN. ARIMA left out of probe 2 (430 fits x ~10 s).
- Measured runtime of the full chapter (fake weights, CPU, 2 threads): about 6 to 7 min (372 s and 415 s in two runs; fine-tune 173 s, probe runs 117 to 146 s,
  45 s of imports on a cold start). Real weights should cost about the same (same shapes); re-measure.

## 3. Main results
- None yet (random weights). Noise checks wired: covariate steps (v2 vs v1, v3 vs v2) per model by cutoff; fine-tuned vs
  zero-shot and vs Chronos-3-small by cutoff (cv10) and by household (block7); best v1 foundation run vs ARIMA/ETS by cutoff;
  probe 1 per-unit correlation differences (t vs ETS); probe 2 Welch t on log MAE ratios households vs aggregates.

## 4. Findings, surprises
- Training-data audit (static table with links): Chronos-3 lists London Smart Meters (cutoff 2025-01-15); Chronos-2 report
  Table 6 lists it (5,560 series); TiRex-2 paper Table 13 lists `monash_london_smart_meters`; TimesFM 3.0 uses GiftEvalPretrain
  minus fev-bench (contains London); t0-gamma not stated (t0 report: t0-alpha trained on GiftEvalPretrain); Timestral not stated.
- **TiRex-2-g contradiction**: card and paper Appendix I say it excludes all GiftEvalPretrain overlap, but the paper's Tables
  12-13 mark `london_smart_meters_with_missing` and `monash_london_smart_meters` as in that corpus. Not usable as a clean control.
- Chronos-3 `cross_learning` defaults to True (Chronos-2: False); set False everywhere (else aggregates and members share a batch).
- Chronos-3 and Timestral fail on Apple MPS (they cast to float64); t0-gamma, TiRex-2 and Chronos-2 run on MPS. Reported in table.
- "MAE on the deviation" equals the plain MAE (profile cancels); probe 1 reports deviation correlation and skill over profile.
- Licences verified on cards: Chronos/t0/TiRex-2 Apache-2.0; Timestral weights modified MIT (USD 20M monthly revenue cap, code
  Apache-2.0); TimesFM 3.0 non-commercial v1.0.

## 5. Verified / risks
- All 28 chunks and all 110 inline expressions run (second full run after edits) (fake weights, scratch store, logging on); no empty inline strings.
- Risks: real weights may change runtime (t0-gamma 256M, Timestral-209M); asserts on probe alignment and fine-tune data end
  are structural. If ch25 runs are absent the results tables say so. Takeaways need a human reading of the real numbers.

## 6. Shared changes requested
- Weights download (section 0). Optional: a `tsf.foundation` helper for per-library predictors, shared with chapter 25.
