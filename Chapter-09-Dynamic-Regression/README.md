# Chapter 9 — Dynamic regression models

Following Chapter 9 of *Forecasting: Principles and Practice* (2nd ed.) by
Rob J Hyndman & George Athanasopoulos — <https://otexts.com/fpp2/>.

| File | What it is |
|---|---|
| `ch09_notes.Rmd` | Section-by-section notes (9.1–9.6), every step in **R** and **Python** |
| `ch09_exercises.Rmd` | All six exercises of 9.7 (every sub-part) in R and Python |
| `ch09_notes_python.ipynb`, `ch09_exercises_python.ipynb` | Python-only versions (auto-generated) |
| `../python/fpp_ch09.py` | `fourier()` identical to `forecast::fourier()`, ARIMA wrappers, regression errors, `cv_lm()` (= `forecast::CV()`) |

## Sections
9.1 Estimation · 9.2 Regression with ARIMA errors · 9.3 Forecasting · 9.4 Stochastic and deterministic trends ·
9.5 Dynamic harmonic regression · 9.6 Lagged predictors · 9.7 Exercises

## Models tested (notes → "Model testing", and `tests/*/test*ch09*`)
| Model | Data | R | Python |
|---|---|---|---|
| OLS vs. regression with ARMA errors | `uschange` | `tslm()`, `Arima(xreg=)` | `statsmodels ols`, `SARIMAX(exog=)` |
| Regression with ARIMA errors (auto) | `uschange`, `elecdaily`, `advert`, `motel` | `auto.arima(xreg=)` | `statsforecast AutoARIMA(X=)` |
| Levels = differences equivalence | `uschange` | `Arima(order=c(1,1,0))` | `SARIMAX` |
| Deterministic vs. stochastic trend | `austa` | `auto.arima(d=0, xreg=trend)`, `auto.arima(d=1)` | `ARIMA(X=trend)`, `AutoARIMA(d=1)` |
| Dynamic harmonic regression K = 1…6 | `auscafe`, `gasoline`, retail | `fourier()` + `auto.arima(lambda=0)` | `fpp_ch09.fourier()` + `AutoARIMA` on logs |
| Lagged predictors (0–3 lags) | `insurance` | `stats::lag` + `auto.arima` | `lag_matrix()` + `AutoARIMA` / `ARIMA` |
| Piecewise trend + ARMA errors | `huron`, `gasoline` | `auto.arima(xreg=)` | `AutoARIMA(X=)` |
| Benchmarks | all | `naive`, `snaive`, `auto.arima` | `fpp.naive`, `fpp.snaive`, `AutoARIMA` |

Exercise 6 needs `data/external/retail.xlsx` (downloaded automatically when online; chunks are skipped if it is missing).

## Run
Open the project in RStudio → `ch09_notes.Rmd` → **Knit**. Tests: `bash tests/run_tests.sh 9`.
