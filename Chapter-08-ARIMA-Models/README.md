# Chapter 8 — ARIMA models

Following Chapter 8 of *Forecasting: Principles and Practice* (2nd ed.) by
Rob J Hyndman & George Athanasopoulos — <https://otexts.com/fpp2/>.

| File | What it is |
|---|---|
| `ch08_notes.Rmd` | Section-by-section notes (8.1–8.10), every step in **R** and **Python** |
| `ch08_exercises.Rmd` | All 18 exercises of Section 8.11 with answers, in R and Python |
| `ch08_notes_python.ipynb`, `ch08_exercises_python.ipynb` | Python-only versions (auto-generated) |
| `../python/fpp_ch08.py` | Python helpers for this chapter (`Arima`, `auto.arima`, `ggtsdisplay`, KPSS, `ndiffs`, `nsdiffs`, `stlf`) |

## Sections
8.1 Stationarity and differencing · 8.2 Backshift notation · 8.3 Autoregressive models ·
8.4 Moving average models · 8.5 Non-seasonal ARIMA models · 8.6 Estimation and order selection ·
8.7 ARIMA modelling in R · 8.8 Forecasting · 8.9 Seasonal ARIMA models · 8.10 ARIMA vs ETS · 8.11 Exercises

## Models tested (notes → "Model testing" section, and `tests/*/test*ch08*`)
| Model | Data | R | Python |
|---|---|---|---|
| Random walk / with drift = ARIMA(0,1,0) | `goog200`, `goog` | `Arima()` | `fpp_ch08.arima()` |
| Simulated AR(1), AR(2), MA(1), MA(2), ARMA(1,1) | simulated | `arima.sim()` | `ArmaProcess` / loops |
| ARIMA(3,0,0), ARIMA(1,0,3), auto | `uschange` | `Arima()`, `auto.arima()` | `arima()`, `auto_arima()` |
| ARIMA(3,1,1), ARIMA(3,1,0) | seasonally adjusted `elecequip` | `Arima()` | `arima()` |
| ARIMA(0,1,1)(0,1,1)₄, ARIMA(0,1,3)(0,1,1)₄ | `euretail` | `Arima()` | `arima()` |
| ARIMA(3,0,1)(0,1,2)₁₂ on logs + 14 alternatives | `h02` | `Arima(lambda=0)` | `arima(lambda_=0)` |
| ETS vs auto ARIMA (tsCV, test set) | `ausair`, `qcement` | `ets()`, `auto.arima()`, `tsCV()` | `AutoETS`, `AutoARIMA`, `fpp.tsCV()` |
| ETS(A,N,N) ≡ ARIMA(0,1,1) | `oil` | `ets()`, `Arima()` | `AutoETS`, `arima()` |
| Exercise models | `wmurders`, `austa`, `usgdp`, `austourists`, `usmelec`, `mcopper`, `hsales` (+`stlf`), retail, `sheep`, `bicoal`, `ukcars` | | |

## R vs Python
* `fpp_ch08.arima()` maximises the same exact likelihood as R's `Arima()` (statsmodels SARIMAX with
  simple differencing, two optimisers, best likelihood kept) and forecasts with statsforecast, so
  coefficients, AICc, forecasts and intervals match R (checked in `tests/python/test_ch08.py`).
* `auto_arima()` is statsforecast's port of `auto.arima()`. Exhaustive searches agree with R; the
  stepwise search sometimes stops at a different model (e.g. `euretail`, `qcement`). Always print the
  chosen model.
* Python's STL seasonal adjustment of `elecequip` differs from R's `stl()` by ≈ 0.03, so `eeadj`
  results differ in the second decimal.

## Run
Open `Forecasting-principles-and-practice.Rproj` in RStudio → open `ch08_notes.Rmd` → **Knit**
(it takes several minutes: many ARIMA fits in both languages). Tests: `bash tests/run_tests.sh 8`.
Exercises 5 and 15 need `data/external/retail.xlsx` (downloaded automatically from the book's site
the first time, or download <https://otexts.com/fpp2/extrafiles/retail.xlsx> yourself).
