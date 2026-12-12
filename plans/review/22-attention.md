# 22-attention: review note (single pass: code, results, interpretation)

## 1. Files
- Wrote `chapters/22-attention.qmd` and this note. Replaces `19.time-series-deep-learning-attention.ipynb` (not deleted).
- Points to chapters 20 (NN basics) and 21 (RNN/LSTM) instead of repeating them; compares with their best runs when they exist in MLflow (`str.starts_with("20-"/"21-")`, skipped with a computed sentence otherwise).

## 2. Variants logged (family `deep-learning`, both `single-h48` and `single-h48-cv10`)
- `LSTMAttention` / `v1-hand-bahdanau-in336`: hand-written PyTorch LSTM encoder-decoder (hidden 32, 16,257 weights) with additive attention over 336 encoder states, calendar sin/cos inputs, teacher forcing 0.5, 600 Adam steps (batch 64, lr 3e-3), per-window standardisation.
- `PatchTST` / `v2-patchtst-p24-in336`: patch 24, stride 24 (15 tokens incl. end padding, asserted), 2 layers, 4 heads, hidden 64, RevIN, 500 steps x 256 windows.
- `TFT` / `v3-tft-calendar-in336`: hidden 32, 4 heads, robust scaler, 300 steps x 64 windows, future-known calendar sin/cos.
- All: input 336, 52 weeks of training before the first cutoff, trained ONCE per protocol (`refit=False`, same for the hand model), seed `config.SEED`, `accelerator="cpu"`, no validation/early stopping.
- Measured full chapter run (scratch store, torch limited to 2 threads because of the load request): 310 s total, of which fits 303 s (cv10: hand 79 s, PatchTST 13 s, TFT 43 s; single: 93/17/57 s). With all threads it should be faster.

## 3. Main results (single-h48-cv10, MAE kWh)
- TFT 0.197, LSTMAttention 0.198, PatchTST 0.210; ETS 0.197, ARIMA 0.187, best ML (LightGBM) 0.196, weekly SN 0.222.
- Noise (paired_compare, 10 windows): best (TFT) not distinguishable from weekly SN (|t| 1.3), ETS (0.1), ARIMA (1.3), best ML (0.1). None of the 3 beats weekly SN by 2 SE. PatchTST is worse than ETS (t 2.2) and ARIMA (t 4.1). LSTMAttention beats PatchTST (t 2.1); TFT vs LSTMAttention t 0.05.
- Single day: LSTMAttention 0.201, TFT 0.219, PatchTST 0.231; none beats the weekly SN (0.159) that day.
- Attention on the test day: hand-written model has no seasonal focus (lift vs uniform: yesterday 0.93, last week 0.78, same time of day 0.90; 231 of 336 effective positions). TFT: same time of day 1.71, yesterday 1.59, last week 0.96, 148 effective positions; 97% of its forecast-row weight is on past positions.
- Takeaways written from these numbers with computed wording; assert that no attention model beats ETS/ARIMA by the noise rule (the "prefer ETS/ARIMA" takeaway depends on it).

## 4. Bugs, surprises, old-notebook claims
- Old notebook's model had no calendar inputs: in my first trial (same architecture, no calendar) MAE 0.354 on cv10 and near-uniform attention; adding sin/cos time-of-day/weekday to encoder and decoder gave about 0.20. The decoder query cannot know which half hour it forecasts without them.
- `neuralforecast` TFT without `futr_exog_list` fills future inputs by repeating the last observed value (read in source, `TFT.forward`). Trial without calendar: MAE 0.311 (different batch size, so not a clean ablation; left as an exercise, not claimed in the text).
- TFT default `windows_batch_size=1024`/256 is very slow on CPU (191 s per fit at 256); reduced to 64.
- The old notebook's "attention lets the model focus on relevant past steps / interpretability" is shown to be only partly true here (hand model diffuse) and the text cites "attention is not explanation".
- Old notebook's `CustomModel` subclass of `BaseModel` was dropped: plain PyTorch is clearer and avoids private neuralforecast APIs.

## 5. Verified by running, risks
- Ran every chunk end to end against the scratch store with logging (after a reduced-steps smoke run); all asserts pass; all 78 inline `N` keys exist. Post-run wording chunks re-checked from the logged forecasts after the last edits.
- Risks: (a) numbers depend on the torch thread count (the hand model gave 0.201 vs 0.198 with different thread settings), so the render will not reproduce these exact values; all directions are computed or asserted. (b) The ETS/ARIMA assert could trip if a re-render lands a model >2 SE better (unlikely: |t| <= 0.2 vs ETS). (c) `assert patch_model.model.head_nf == ...` depends on neuralforecast 3.4 internals. (d) The slowest chunk is `fit` (about 5 min at 2 threads).
- Lightning prints are suppressed by logger levels and `#| output: false` on the fit chunk; no `lightning_logs/` written (`logger=False`).

## 6. Shared changes requested (not made)
- Add `"deep-learning"` to `tsf.tracking.FAMILIES` (the chapter asserts it, like chapter 21; I patched it only in my scratch script).
