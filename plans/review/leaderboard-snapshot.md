## Best run per chapter, single-h48-cv10 (10 daily windows), sorted by MAE

| chapter                  | model            | iteration                |   mae |   rmse |   mase |   coverage_80 |   fit_seconds |
|:-------------------------|:-----------------|:-------------------------|------:|-------:|-------:|--------------:|--------------:|
| 05-arima                 | ARIMA            | v4-sarima-200-011-s48    | 0.187 |  0.331 |  1.089 |         0.838 |       103.005 |
| 13-ensembles             | Median           | v2-median                | 0.188 |  0.332 |  1.093 |       nan     |       143.628 |
| 07-statistical-models    | MSTL             | v4-mstl-48-336-autoarima | 0.195 |  0.333 |  1.136 |         0.773 |         6.374 |
| 11-machine-learning      | LightGBM         | v3-lags-rolling-calendar | 0.196 |  0.348 |  1.14  |       nan     |         7.075 |
| 12-ml-strategies         | XGBoost          | v4-multioutput           | 0.196 |  0.332 |  1.141 |       nan     |         7.714 |
| 04-exponential-smoothing | ETS              | v4-ana-s48               | 0.197 |  0.335 |  1.143 |         0.815 |        16.291 |
| 06-regression            | LinearRegression | v6-static-fourier-16w    | 0.205 |  0.348 |  1.192 |       nan     |         0.367 |
| 10-target-transforms     | LightGBM         | v4-log1p                 | 0.207 |  0.353 |  1.203 |       nan     |         2.954 |
| 03-baselines             | SeasonalNaive    | v2-weekly-s336           | 0.222 |  0.408 |  1.289 |         0.815 |         0.004 |

Weekly seasonal naive MAE: 0.222. Runs beating it: 21 of 72.

## block7-h48 (34 households, one test day)

| chapter              | model         | iteration             |   mae |   mase |   fit_seconds |
|:---------------------|:--------------|:----------------------|------:|-------:|--------------:|
| 15-local-forecasting | ETS           | v1-ana-s48            | 0.138 |  0.853 |         4.005 |
| 15-local-forecasting | XGBoost       | v1-local-lags-rolling | 0.163 |  0.953 |         8.143 |
| 15-local-forecasting | ETS           | v2-aaa-s48            | 0.16  |  0.961 |         4.049 |
| 15-local-forecasting | SeasonalNaive | v2-weekly-s336        | 0.172 |  1.037 |         0.026 |
| 15-local-forecasting | MSTL          | v1-mstl-48-336        | 0.187 |  1.108 |        15.247 |
| 15-local-forecasting | SeasonalNaive | v1-daily-s48          | 0.18  |  1.109 |         0.037 |
