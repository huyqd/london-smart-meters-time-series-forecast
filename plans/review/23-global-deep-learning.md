# 23-global-deep-learning: review note

1. **Files**: `chapters/23-global-deep-learning.qmd` (new), this note. Replaces `20.time-series-global-deep-learning.ipynb` (not deleted). Despite its title, the old notebook trained on **one household** (MAC000193) only; nothing global in it. Only the model list and the `scaler_type` idea were reused.

2. **Variants logged** (scratch store, protocol `block7-h48`, family `deep-learning`, chapter `23-global-deep-learning`), all CPU, seed 42, input 336, h 48, MAE loss, batch_size 34 series, no early stopping:
   - NHITS `v1-nhits-standard` (1000 steps, 256 windows/step, mlp 3x[256,256], pool [8,4,1], downsample [24,4,1]): 32 s
   - NHITS `v2-nhits-identity` (same, no scaling): 33 s
   - LSTM `v3-lstm-standard` (500 steps, 128 windows/step, 2x64 encoder, 2x64 decoder): 117 s
   - NHITS `v4-nhits-cold-start` (v1 settings, 2 folds of 17 households, each household forecast by the network trained on the other fold): 40 s
   - Plus an unlogged seed check (v1 with seeds 1 and 2): about 50 s.
   - **Measured full chapter run: about 5 minutes** (OMP_NUM_THREADS=2, machine at load ~40); slowest chunk `fit-global` (~180 s).

3. **Main results** (34 households, one test day; paired_compare by unique_id on MAE):
   - Mean MASE: NHITS 0.829, ETS(A,N,A) local 0.853, NHITS identity 0.842, cold start 0.857, LSTM 0.890, local XGBoost 0.953, weekly SN 1.037.
   - NHITS vs local ETS: **not distinguishable** (MAE diff +0.0006, t 0.2; MASE diff -0.024, t -1.0; NHITS wins 20 of 34). Mean MAE and mean MASE point in opposite directions.
   - NHITS better than local XGBoost (t -2.8, 25 of 34) and than weekly SN (t -3.4). LSTM vs weekly SN: t -2.0 (passes, borderline). NHITS better than LSTM (t -2.2), with different budgets.
   - Scaling: identity worse by 0.013 MASE (larger than seed spread 0.005) but not distinguishable across households (t -1.5). No sign that small households benefit more (+0.012 small half vs +0.015 large half).
   - Cold start: 0.028 worse than v1 (NHITS better, clear), not distinguishable from local ETS.
   - Wins (5 models): ETS_ANA most frequent with 11 of 34; NHITS + LSTM together 15.
   - Seed spread over 3 seeds: 0.829 to 0.834 mean MASE.
   - Chapter 16 had no runs in the store: the comparison is coded (`chapter` starting with `16-`, best non-baseline by MASE) and skipped when absent.

4. **Library facts and surprises**
   - `scaler_type` in neuralforecast is **per window** (TemporalNorm over the input window, horizon masked), not per series. Text says so.
   - Defaults differ: NHITS `scaler_type="identity"`, LSTM `"robust"`; set explicitly.
   - `unique_id` is not a model input. ACORN is constant in the panel (all 34 are ACORN-D, Affluent), so no static feature was fitted; explained in text, exercise 3.
   - LSTM results were bit-identical across two runs; NHITS v1 moved slightly (0.8281 vs 0.8288 MASE) between a default-thread and a 2-thread run: CPU results can depend on the thread count.
   - Bug of my own fixed: `datetime - pl.duration(...)` builds an expression, not a datetime; use `timedelta`.

5. **Verified by running** (scratch store, logging on): every chunk and every inline expression, the first run end to end (failed at cold start on the bug above, fixed), then twice with the three global fits loaded back from MLflow instead of retrained. Risks on render:
   - `assert N["v"][("NHITS", "WeeklySN")] == "NHITS better"` (t -3.4, safe) and mean MASE of both networks below weekly SN (LSTM margin 0.15, safe).
   - Close calls use computed wording (NHITS vs ETS verdict, seed-spread comparisons, scaling, cold start). The LSTM vs weekly SN verdict (t -2.0) could flip to "not distinguishable"; its sentence quotes the verdict, it does not assert it.
   - Render time could double on a busy machine; the global fits do not parallelise beyond torch threads.
   - The cost ratio compares this chapter's timing with chapter 15's logged timing (different runs, different load).

6. **Shared changes requested**: none required. Optional: once chapter 16 logs, re-render this chapter so its global boosting row and paired line appear.
