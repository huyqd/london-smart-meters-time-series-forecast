# 21-recurrent-networks: review note

1. **Files.** Wrote `chapters/21-recurrent-networks.qmd` and this note. Replaces `18.time-series-deep-learning.ipynb` (not deleted).
   Content: Elman RNN, BPTT with the Jacobian product, vanishing/exploding gradients (with a measured gradient-vs-lag figure at
   initialisation), LSTM and GRU with every symbol defined, three ways to produce 48 steps, and a check of what the
   `neuralforecast` direct decoder actually sees. Hand-written LSTM cell (verified equal to `nn.LSTM` to 1e-8) trained with a plain loop.
2. **Variants** (family `deep-learning`, both `single-h48` and `single-h48-cv10`, 10 runs total):
   `RNN v1-direct-in336-h64`, `LSTM v1-direct-in336-h64`, `GRU v1-direct-in336-h64`, `RNN v2-recursive-in336-h64`, `HandLSTM v1-scratch-in336-h32`.
   Settings: input 336 (one week), 2 layers x 64 units, MLP decoder 2 x 64, max_steps 300, lr 1e-3, windows_batch 128,
   scaler `robust`, seed `config.SEED`, CPU, no validation/early stopping. Hand LSTM: 1 x 32, 600 steps, batch 64, lr 3e-3, clip 1.
   **Refit choice:** one training run per model on data before the first cv10 cutoff (`refit=False`); `single-h48` is the last window of
   that run (stated in text and in the logged params). ETS/ARIMA refit per window, so the comparison slightly favours them.
   **Measured runtime** of a full scratch run of all chunks: 278 s (fits 270 s: LSTM 119, GRU 67, recursive RNN 36, RNN 29, HandLSTM 19).
3. **Results (cv10 MAE):** LSTM 0.215, RNN 0.223, GRU 0.223, HandLSTM 0.228, recursive RNN 0.391; weekly SN 0.222, ETS 0.197, ARIMA 0.187, best ML (LightGBM) 0.196.
   - Best recurrent (LSTM) vs weekly SN: not distinguishable (t = -0.3). None of the 5 beats the naive by 2 SE.
   - LSTM vs ARIMA: ARIMA lower (t = +2.9). vs ETS: not distinguishable (t = +1.8). vs best ML: not distinguishable (t = +1.7).
   - LSTM vs RNN: LSTM lower (t = -2.7); GRU vs RNN: not distinguishable; GRU vs LSTM: LSTM lower (t = +2.7). Gaps <= 0.0075 kWh, one seed: text calls the cell order tentative.
   - Recursive RNN vs direct RNN: much worse (+0.168 kWh, t = +12.7); its forecasts are nearly flat (sd 0.081 vs 0.50 actual).
   - HandLSTM vs library LSTM: LSTM lower, borderline (t = +2.1).
   - Single day: weekly SN wins (0.159); no recurrent variant beats it.
   - Chapter 20 runs did not exist in the scratch store; the chapter reads the best run of any chapter starting `20-` when present (conditional sentence, extra noise check row).
4. **Library surprises and old-notebook claims.**
   - `neuralforecast` 3.4 `LSTM/RNN/GRU` with `recurrent=False` decode from the encoder states of the **last h positions** of the input
     window: the forecast for step k comes from the state at t-48+k, so step 1 never sees the last 47 readings (except via scaling).
     Verified by perturbing inputs of an untrained model (`decoder-check` chunk, asserted). The old notebook's custom models copied this without saying so.
   - Default LSTM init (forget bias 0) vanishes almost as fast as an Elman RNN at initialisation (1e-10 vs 1e-13 at lag 48); forget bias 3 keeps 0.18.
   - Old notebook claims "GRUs often just as effective / faster": the GRU here is level with the RNN and slightly behind the LSTM, and faster than LSTM (67 vs 119 s). Old notebook had no measured results to copy.
   - Networks' forecasts have about half the standard deviation of the data (damped peaks). The gap to ARIMA is larger in steps 1 to 24 (+0.037) than 25 to 48 (+0.019).
5. **Verified:** full chapter run once against the scratch store (all chunks, logging on), then the analysis chunks re-run from the logged forecasts with 2 threads; every inline expression evaluated without error. LSTM MAE matched an earlier timing run to 5 digits (CPU seeds reproducible here).
   **Risks:** asserts in `noise` (recursive RNN clearly worse, no model beats ARIMA, none beats SN by 2 SE, best model's daily-MAE correlation with SN below that with ARIMA) and `decoder-check`. Borderline verdicts (|t| 1.5 to 3) are computed text, listed in the chapter. Lightning may print a few lines in the `fit` chunk (it has `output: false`). Render time grows under load (LSTM fit is the slowest chunk).
6. **Shared change requested:** add `"deep-learning"` to `tsf.tracking.FAMILIES`. The chapter asserts it in `setup` (my scratch run patched it in the runner script only). Chapters 20 to 24 likely need the same family name.
