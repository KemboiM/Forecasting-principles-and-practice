# Chapter 12 — Some practical forecasting issues

Following Chapter 12 of *Forecasting: Principles and Practice* (2nd ed.) by
Rob J Hyndman & George Athanasopoulos — <https://otexts.com/fpp2/>.

| File | What it is |
|---|---|
| `ch12_notes.Rmd` | Section-by-section notes (12.1–12.9), every step in **R** and **Python** |
| `ch12_exercises.Rmd` | The book has **no exercises** for this chapter — these are **my own practice problems** (clearly labelled), in R and Python |
| `ch12_notes_python.ipynb`, `ch12_exercises_python.ipynb` | Python-only versions (auto-generated) |
| `export_m1_short.R`, `m1_short_series.csv` | The 144 short M1-competition series (package `Mcomp`) exported for the Python half of Section 12.7 |

Python helpers for this chapter: `python/fpp_ch12.py` (Croston, Friedman's super smoother,
`na_interp`, `tsoutliers`, `tsclean`, scaled logit, backcasting, h-step fitted values).
Croston, `na_interp` (non-seasonal), `supsmu`, `tsoutliers` and `tsclean` reproduce R exactly.

## Sections
12.1 Weekly, daily and sub-daily data · 12.2 Time series of counts · 12.3 Ensuring forecasts stay within limits ·
12.4 Forecast combinations · 12.5 Prediction intervals for aggregates · 12.6 Backcasting ·
12.7 Very long and very short time series · 12.8 Forecasting on training and test sets ·
12.9 Dealing with missing values and outliers

## Models tested (notes → "Model testing" section, and `tests/*/test*ch12*`)
| Model | Data | R | Python |
|---|---|---|---|
| STL + ETS, dynamic harmonic regression (K by AICc), TBATS | `gasoline` | `stlf`, `Arima/auto.arima(xreg = fourier)`, `tbats` | `fpp_ch11.stlf`, statsforecast `ARIMA/AutoARIMA`, `AutoTBATS` |
| Croston's method | `productC` | `croston()` | `fpp_ch12.croston`, statsforecast `CrostonClassic` |
| ETS on log / scaled logit | `eggs` | `ets(lambda = 0)` | statsforecast `AutoETS` + transforms |
| ETS, ARIMA, STL-ETS, NNAR, TBATS + combination | `auscafe` | as in the book | statsforecast + `fpp_ch11` |
| Simulated intervals for a 6-month total | `gas` | `simulate(ets)` | statsmodels `ETSModel.simulate` |
| ARIMA backcasts | `euretail` | reversed `auto.arima` | reversed `AutoARIMA` |
| ARIMA(2,1,1)(0,1,2)[12]: h-step fitted, one-step test forecasts | `auscafe` | `fitted(h = 12)`, `Arima(test, model = )` | statsforecast estimates in a statsmodels `SARIMAX` |
| `na.interp`, `tsoutliers`, `tsclean` + ETS | `gold` | forecast package | `fpp_ch12` |

## Notes
* The book's 25 × `auto.arima()` search for the gasoline Fourier order takes ~15 minutes; I pick
  K by AICc with fixed ARIMA(0,1,2)+drift errors (both languages choose K = 13, as in the book),
  then run `auto.arima()` once. The original code is shown for reference.
* statsmodels' STL and statsforecast's TBATS need an integer period, so 52 is used for weekly data in
  Python (R uses 52.18).

## Run
Open `Forecasting-principles-and-practice.Rproj` in RStudio → open `ch12_notes.Rmd` → **Knit**.
Tests: `bash tests/run_tests.sh 12`.
