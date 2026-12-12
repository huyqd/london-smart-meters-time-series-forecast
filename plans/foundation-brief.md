# Brief: foundation model chapters (25 and 26)

Read in this order and follow them: `plans/final-migration-brief.md` (all rules: no quarto render, private scratch
MLflow store via `scripts/scratch_mlflow.py` + `TSF_MLFLOW_DIR`, edit only your own files, no git writes, noise checks,
computed wording, Takeaways from real numbers), then `plans/foundation-models-plan.md` (what the two chapters cover
and why, the model shortlist with licences, and the contamination evidence), then `AGENTS.md`.

## Shared tools already in place

- Packages installed (latest releases): `chronos-forecasting` 3.0.0 (module `chronos`: Chronos-3 and Chronos-2),
  `timesfm[torch]` 3.0.2 (`timesfm`), `tfc-t0[torch]` 0.6.1 (`t0`), `tirex-2` 0.5.0 (`tirex2`), `timestral` 1.0.0
  from Mistral's GitHub (`timestral`). Read each package's own README/docstrings in `.venv/lib/python3.14/site-packages/`
  for the API instead of guessing; check defaults (context length, quantile levels, device, dtype).
- `tsf.foundation.zero_shot_cv(series, predict, protocol=..., model=..., context_length=...)` runs a pretrained model
  over the protocol's cutoffs and returns `(cv_frame, predict_seconds)` in the book's layout (median as point forecast,
  `-lo/-hi-80/95` from quantiles 0.025, 0.1, 0.5, 0.9, 0.975). It was verified to reproduce the logged seasonal naive
  exactly. You write one small `predict(context, future, quantiles) -> array (n_series, n_quantiles, h)` per model.
  Wrap it in `tsf.cvrun.CVVariant(..., intervals=True)` and log with `run_variants` (family `foundation`, now in
  `tracking.FAMILIES`); pass the measured predict seconds as the cost.
- Model weights download into the Hugging Face cache (outside the repo) on first use. Chapter 25 and 26 agents share
  the cache; downloading the same model at the same time is fine.

## Compute and devices

- CPU by default with `torch.set_num_threads(config.TORCH_THREADS)` for repeatable numbers. Larger sizes
  (Chronos-3 base/large, Timestral 209M, TimesFM 3.0) may need Apple MPS (`device="mps"` / `device_map="mps"`):
  try it, check the forecasts are finite and match CPU on a small case, and if a size is impractical leave it out and
  say so. State the device of every logged run in its params.
- Budget for the real render: about 15 minutes per chapter. Zero-shot inference over 10 windows is usually cheap; the
  big costs are large models on CPU, long contexts, and fine-tuning.

## Honesty rules specific to these chapters

- Every results table and every takeaway that compares a foundation model with the book's other models must carry
  the contamination caveat for that model (which listed sources contain the London data, or "unknown").
- Model cards are vendor claims. Quote them as claims, not facts; the book tests them on its own data.
- Report median and mean separately if a library returns a mean as its point forecast.
