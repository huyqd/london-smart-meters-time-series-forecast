# 24-probabilistic-deep-learning: review note

1. **Files.** Wrote `chapters/24-probabilistic-deep-learning.qmd` and this note. Replaces `21.time-series-probabilistic-deep-learning.ipynb` (not deleted). The old notebook was a copy of the point deep-learning notebook (RNN, LSTM, NHITS, Autoformer, TFT and others, MAE loss) with one default DeepAR. Nothing probabilistic was reused except the idea of DeepAR, and no numbers were copied.
2. **Variants.** Family `probabilistic` (no deep-learning family exists, see 6). Logged under `single-h48` and `single-h48-cv10`: `DeepAR` `v1-deepar-studentt`; `NHITS` `v2-nhits-normal`, `v3-nhits-studentt`, `v4-nhits-tweedie-p15`, `v5-nhits-mqloss`. Every variant uses `level=config.LEVELS`, so it logs the shared `coverage_80/95` and `winkler_80/95`. Settings: input 336, robust scaler, 300 steps (N-HiTS) or 200 (DeepAR, LSTM 64 units), batch 256 windows, CPU, `torch.set_num_threads(2)`, `random_seed=config.SEED` plus `torch.manual_seed`, no early stopping, `refit=False` (trained once per protocol, stated in the text). **Measured full chapter run: 144 s** (fit chunk 138 s; one DeepAR fit 47 s, one N-HiTS fit about 5 s), with logging into the scratch store. Two runs gave identical metrics (deterministic on CPU at 2 threads).
3. **Main results (cv10).**
   - Best intervals: NHITS MQLoss, winkler_80 0.996 against ARIMA 1.321, ETS 1.316 and weekly SN 1.647. Lower than each in 10, 9 and 10 of 10 windows (t = 5.0, 4.5, 5.2). Coverage 78% / 96%, the only variant within 2 per-window SE of nominal at both levels. MQ vs Student-t head: not distinguishable (t = 1.1).
   - Point MAE: the best network (NHITS Tweedie, 0.206) is worse than ARIMA (0.187; t = 3.0, wins 1 of 10) and not distinguishable from ETS or the weekly SN.
   - The family matters: Normal head MAE 0.366, winkler_80 1.544; Student-t 0.211, 1.062. Normal and Student-t put 100% and 91% of their 95% lower bounds below zero. Clipping at zero lowers the Student-t winkler_80 to 1.013 with no coverage change. Tweedie never goes below zero but over-covers (91% / 98%).
   - DeepAR fails: coverage 46% / 68%, MAE 0.379 (worse than the daily SN). Its point forecast misses the 10:00 peak (0.06 kWh forecast against a mean of 1.44). Its interval width is negatively correlated with the daily level (-0.61), while the N-HiTS heads are at +0.91 to +0.96.
   - Single day: the best interval network is the Student-t head; it beats ARIMA on winkler_80 there too.
   - The MQ head had 81 of 480 rows with crossed quantiles.
   - Chapters 17, 18 and 20 to 22 had no runs in my scratch store. The code picks their best runs automatically (best winkler_80 for `17-*` and `18-*`, best MAE for `20-*` to `22-*`), adds them to the tables and noise checks, and prints a fallback sentence when they are absent. I tested both paths, the second by substituting chapters 05 and 11 or 12.
4. **Library facts (from the source, nf 3.4).**
   - DeepAR's recurrent prediction feeds back the distribution **mean**, not samples, so it does not produce the paper's sample paths.
   - The Tweedie dispersion is fixed at 1 (there is a TODO in the source).
   - `MQLoss` does not sort its quantiles. Its point output is only `-median` (there is no plain `{model}` column); distribution heads return the sample mean as `{model}` plus `-median`.
   - The Student-t degrees of freedom are at least 3 (`3 + softplus`).
   - For the Tweedie head the mean beats the median on MAE (0.206 against 0.236).
   - Every forecast origin is 23:30, so the forecast step and the time of day cannot be separated. The width plot says so.
   - A harness bug I fixed: `group_by("cutoff")` order is random, so exact float equality between two means can fail. The code uses `np.allclose` and sorts first.
5. **Verified and risks.**
   - I ran every chunk against the scratch store (`/tmp/24-probabilistic-deep-learning/ml`) and evaluated every inline expression without error. No render.
   - Asserts that could trip if numbers move (`takeaway-checks`):
     - an N-HiTS head has the best winkler_80 and clearly beats ARIMA;
     - the best-MAE network does not beat ARIMA and is worse in MAE;
     - the best interval network vs the runner-up head and the best-MAE network vs the weekly SN are both "not distinguishable";
     - Normal is the worst N-HiTS head on MAE and winkler_80;
     - DeepAR is below nominal and worse than the daily SN;
     - Tweedie has no negative bounds;
     - DeepAR's width correlation is below 0 and the N-HiTS correlations are above 0.
   - These are deterministic at 2 threads on this machine; another CPU or BLAS could change the training.
   - A ch17 or ch18 run without interval forecasts is skipped in the noise table rather than failing.
   - Render time should be about 2.5 to 4 minutes under load.
6. **Shared changes requested (not made).**
   - Add a deep-learning family to `tracking.FAMILIES` (for example `"neural"`), or confirm `probabilistic` for chapter 24.
   - Add a `paired_compare` option for the Winkler score (`metric="winkler_80"`). I wrote a local `paired_winkler` and assert that it reproduces the logged winkler_80.
