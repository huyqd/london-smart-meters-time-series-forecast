# Plan: time series foundation models (chapters 25 and 26)

Status: **draft for review, nothing implemented.** Research done 2026-12-12 from Hugging Face model cards, the
public dataset listings and PyPI (web search was unavailable in this environment).

## 1. Candidate models (state as of December 2026)

### How the list was checked

Web search was blocked in this environment, so the list comes from primary sources, read directly:

1. **The GIFT-Eval leaderboard's raw results** (`Salesforce/GIFT-Eval` space, updated 2026-12-11): 196 evaluated
   models, each with a config (model type, declared test leakage, replication code) and per-dataset scores. Ranked
   here by geometric-mean CRPS and MASE relative to seasonal naive over its 97 datasets.
2. The Hugging Face model index (time series forecasting tag, by downloads and by creation date).
3. Each candidate's model card, licence file and PyPI release.

The leaderboard's top places are held by **agentic systems** (LLM-orchestrated pipelines over other models, mostly
without code), which are not single models a reader can run. Among **single open models with replication code and
no declared test leakage** (80 models), the top 15 lie close together (CRPS 0.430 to 0.456 relative to seasonal
naive), so contamination and practicality matter more than leaderboard order. Not covered: API-only models that never
submitted to GIFT-Eval, and anything released after 2026-12-11.

### Shortlist

| Model | GIFT-Eval rank (single open models) | Licence | Install | Covariates |
|---|---|---|---|---|
| **Chronos-3** (Amazon, 2026-11-30) | 1 (large), 3 (base), 5 (small), 12 (mini), 16 (tiny) | Apache-2.0 | PyPI `chronos-forecasting` 3.0.0, resolved | past and future-known |
| **Timestral** (Mistral AI, 2026-10) | 8 (209M), 10 (123M), 19 (28M) | modified MIT (no rights above USD 20M monthly company revenue) | **GitHub only**, not yet verified (needs your approval) | past and future-known |
| **t0-gamma** (The Forecasting Company, 2026-10) | 13 | Apache-2.0 | PyPI `tfc-t0` 0.6.1, resolved | future-known |
| **TimesFM 3.0** (Google, 2026-08) | 14 | **non-commercial only** | PyPI `timesfm[torch]` 3.0.2, resolved | xreg needs jax+CUDA: no |
| **TiRex-2** (NX-AI, 2026-06) | 23 (pretrained), 31 (zero-shot) | Apache-2.0 | PyPI `tirex-2` 0.5.0, not yet resolved | past and future-known |
| Chronos-2 (for fine-tuning) | 41 | Apache-2.0 | same package as Chronos-3 | yes, fine-tuning supported |

Dropped from the first draft: **TiRex** (rank 46, superseded by TiRex-2) and **Toto 2.0** (ranks 29 to 53 by size).

Strong but not used: **PDM** (rank 2, Flashmind; no open weights on Hugging Face), **TimeH2O** (rank 4; gated and
non-commercial), **Zitra-Titan** (rank 6; 3.5B parameters, single author), **Simons** (ranks 15+; no PyPI package),
IBM **PatchTST-FM r2 / TTM r3** (`granite-tsfm` needs Python < 3.14 and torch < 2.12), **Moirai 2** (`uni2ts` pins
torch < 2.5; non-commercial).

## 2. The critical issue: they have probably seen our data

- `Salesforce/GiftEvalPretrain` contains `lcl` (Low Carbon London, our source), `london_smart_meters_with_missing`
  and `smart`. `autogluon/chronos_datasets` contains `monash_london_smart_meters`.
- Chronos-3's own `TRAINING_DATA.md` lists **London Smart Meters (Monash archive)**. Its decontamination removed only
  fev-bench and TIME series, and our data is in neither.
- TiRex and TiRex-2 list `autogluon/chronos_datasets` (which holds the London data); TTM, PatchTST-FM and Moirai list GiftEvalPretrain; TimesFM 3.0 uses GiftEvalPretrain minus fev-bench
  overlap (so London stays in). t0-gamma and Timestral do not state their sources on their cards: unknown, to be checked in their papers or repositories.
- The Monash version covers every household to February 2014, i.e. **our test days**. A zero-shot score on this
  data may partly be memory, not skill. Reporting raw leaderboard numbers as if they were fair would mislead.

Plan: make contamination a first-class topic instead of a footnote (section 4, chapter 26).

## 3. Chapter 25: Foundation models, zero-shot

- **Theory:** what a foundation model is; tokenisation (Chronos-style value binning vs patching); decoder-only vs
  encoder-decoder; in-context learning; scaling (mean or instance normalisation); quantile heads; why zero-shot can
  work; what pretraining corpora contain.
- **Fit on London data**, same protocols as the rest of the book: `single-h48`, `single-h48-cv10` (one household)
  and `block7-h48` (34 households). Zero-shot, no training; the context is the series before each cutoff.
- **Iterations (family `foundation`, new):** per model, context length (for example 2,048 vs 8,192 half hours) and
  model size (Chronos-3 tiny / small / base / large if feasible on CPU or MPS; Timestral 28M vs 209M), keeping the count
  within the time budget.
- **Point and interval scoring:** median as the point forecast (MAE-optimal), quantiles 0.025 / 0.1 / 0.9 / 0.975
  so the shared `coverage_80/95` and `winkler_80/95` compare directly with chapters 17, 18 and 24.
- **Comparison with the book's best** using the paired noise check: ARIMA (point), LightGBM quantiles and conformal
  ETS (intervals), local ETS and global N-HiTS (panel). Cost per forecast and model size reported.

## 4. Chapter 26: Foundation models in practice

- **Covariates:** temperature and calendar as future-known inputs where supported (Chronos-3, Timestral, t0-gamma,
  TiRex-2). Chapter 06 found temperature did not help the regression: does it help here?
- **Fine-tuning:** Chronos-2 supports it (Chronos-3 does not yet). Fine-tune on the training part of the panel,
  compare with zero-shot, with the same noise check.
- **Contamination study:**
  - Training-data audit table (which model lists which source), from the cards.
  - Probe 1, skill on the unpredictable part: on the test days, correlate each model's deviation from the household's
    typical daily profile with the actual deviation. Models without memory should show little skill there; a large,
    systematic advantage for models trained on the data is a warning sign (labelled as evidence, not proof).
  - Probe 2, series that do not exist in any corpus: aggregates (for example the total of block 7, and random groups
    of households) are new series built from the same data. Compare each foundation model's advantage over ETS/ARIMA
    on seen single households vs unseen aggregates.
  - What would settle it: data recorded after the models' training cutoffs (Chronos-3: 2025-01-15). Not available in
    this repository; stated as a limitation and an exercise.
- **Practical guidance:** latency on CPU, memory, licences, when a foundation model is a sensible default and when a
  seasonal ETS/ARIMA is enough.
- Out of scope: Chronos-3 text steering (needs an external LLM service and cloud credentials).

## 5. Implementation steps (after approval)

1. Add the packages with `uv add` (Timestral from GitHub only after approval) (latest versions, checked against PyPI, held-back report), add the
   `foundation` family, and a small `tsf.foundation` helper that turns each library's output into the book's
   cross-validation frame (`unique_id, ds, cutoff, y, model, model-lo-80/95, model-hi-80/95`).
2. Download weights once into the Hugging Face cache (outside the repo; about 2 to 4 GB for the planned sizes).
3. Two chapter agents in parallel (25 and 26) with the same rules as before: scratch MLflow store, no render, noise
   checks, computed wording; then render 25 and 26 sequentially, check, commit, fast-forward `master`.
4. Update the preface, README (chapter map, licences, contamination note) and glossary.

Budget: each chapter under about 15 minutes on CPU. If a large size needs a GPU, use MPS if it works, otherwise
leave it out and say so.
