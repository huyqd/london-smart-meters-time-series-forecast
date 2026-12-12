# Chapter 25 review: Foundation models, zero-shot forecasting

**Blocker first: the real weights could not be downloaded in my sandbox.** Configs and model cards download, but every
`model.safetensors` request returns HTTP 403 from Hugging Face's CDN (`cas-server.xethub.hf.co`, and
`us.aws.cdn.hf.co` with `HF_HUB_DISABLE_XET=1`). Running outside the sandbox was refused by the permission classifier.
So **no real foundation-model numbers exist yet**, and the interpretation and Takeaways are written as computed
wording (they branch on the real verdicts) rather than from numbers I have seen.

## 1. Files
- `chapters/25-foundation-models.qmd` (new, about 990 lines). No old notebook replaced.
- This note. Scratch: `/tmp/25-foundation-models/` (`download_weights.py`, `run_chapter.py`, a random-weight HF cache).

## 2. Variants (family `foundation`, each under `single-h48`, `single-h48-cv10`, `block7-h48`: 39 runs)
- Main, T = 2048: v1-chronos3-large-c2048 (Chronos-3), v2-timestral-209m-c2048 (Timestral), v3-t0-gamma-c2048
  (t0-gamma), v4-timesfm3-c2048 (TimesFM-3.0), v5-tirex2-c2048 (TiRex-2).
- Size sweep: v6/v7/v8 Chronos-3 tiny/small/base, v9 Timestral-28M. Context sweep: v10/v11 Chronos-3 large T = 512/8192,
  v12/v13 Timestral-209M T = 512/8192. All on CPU, 2 threads, float32; univariate (Chronos `cross_learning=False`).
- **Measured runtime of the full chapter: 160 to 180 s** (three runs), with randomly initialised weights built from
  the real `config.json` files. Compute is the same as with real weights; the download (about 7 GB) is not included.
  Slowest: Chronos-3 large T = 8192 on the panel (about 51 s); everything else is seconds.

## 3. Main results and noise verdicts
- None yet (random weights). The chapter computes: per-window paired MAE checks of each main model against ARIMA and
  ETS, per-window paired 80% Winkler against ARIMA and the best interval run of ch17/18/24 (currently ch17
  `v6-lgbm-quantile`, 0.919), per-household paired MAE against ch15 ETS and ch23 `v1-nhits-standard`, and per-household
  Winkler against ch15 ETS; plus size and context sweeps by window. Every comparison carries the contamination status.

## 4. Library surprises and decisions
- TimesFM 3.0 and TiRex-2 output only the 9 deciles: their 0.025/0.975 quantiles are **extrapolated by the chapter**
  (normal-shape scaling of each side's 10-90 width), flagged `q95=extrapolated` in params and in every table.
- TiRex-2 does not clip at zero, so its 0.1 quantile can be negative; clipping the extrapolated 0.025 at zero then made
  the 95% interval narrower than the 80% one (307 crossed rows in a test). Fixed: lower tail = min(q0.1, max(0, ext)).
- Chronos-3 has no 0.025/0.975 level (interpolated between 0.02 and 0.03); `cross_learning=True` by default mixes the
  series of a batch; symmetric averaging is skipped for contexts with minimum 0; contexts of 1,024 steps or fewer are
  upsampled 4x (affects the T = 512 sweep). All stated in the text.
- Every library's point output is the median (TimesFM `forecast` asserted equal to its 0.5 decile); no means.
- TiRex-2's first call takes about 18 s (kernel warm-up): the chapter warms each model up on the oldest data and reports
  load+warm-up separately from `fit_seconds` (= wall time of the zero-shot CV).
- Contamination: no training-data statement in t0-gamma's or Timestral's card, README or installed package, so both stay
  **unknown**. Confirmed by listing: `Salesforce/lotsa_data` and `GiftEvalPretrain` hold `lcl`,
  `london_smart_meters_with_missing`, `smart`; `autogluon/chronos_datasets` holds `monash_london_smart_meters`
  (TiRex-2's card lists both lotsa and chronos_datasets: **listed**).

## 5. Verified by running, and render risks
- Every chunk ran end to end three times against the scratch store with random weights; all 80 inline expressions
  evaluate to non-empty text; labels unique; no em dashes.
- Asserts that could trip on the real render: no variant fails; all forecasts finite; TimesFM point = median; the
  Winkler formula reproduces the logged metric; ch15/ch23 panel forecasts cover all 34 households.
- Not verified: real-weight numbers, wording of the result bullets and Takeaways against real numbers, and whether
  Chronos-3 large really loads within memory next to the coordinator's other jobs (fp32 on CPU is about 6 GB).

## 6. Shared changes requested (not made)
- **Network:** run `uv run python /tmp/25-foundation-models/download_weights.py` where the HF CDN is reachable (or allow
  it in the sandbox), then render. Chapter 26 will need the same.
- `run_variants`: an optional cost override, so the logged `fit_seconds` can be the model-call seconds from
  `zero_shot_cv` (now it is the CV wall time, which also includes slicing the context).
- `tsf.foundation`: a shared `to_levels` (interpolate/extrapolate quantile levels) so chapters 25 and 26 handle the
  decile-only models the same way.
- After the real render, re-read "Reading the results" and the Takeaways once: they are computed, but nobody has yet
  read them against real numbers.
