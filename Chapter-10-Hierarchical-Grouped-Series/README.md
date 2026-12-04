# Chapter 10 — Forecasting hierarchical or grouped time series

Following Chapter 10 of *Forecasting: Principles and Practice* (2nd ed.) by
Rob J Hyndman & George Athanasopoulos — <https://otexts.com/fpp2/>.

| File | What it is |
|---|---|
| `ch10_notes.Rmd` | Section-by-section notes (10.1–10.7), every step in **R** (`hts`) and **Python** (`hierarchicalforecast` + numpy) |
| `ch10_exercises.Rmd` | All five exercises of 10.8 in R and Python |
| `ch10_notes_python.ipynb`, `ch10_exercises_python.ipynb` | Python-only versions (auto-generated) |
| `../python/fpp_ch10.py` | Summing matrices, every reconciliation method written as matrix algebra (`S P ŷ`), `hts`-identical shrinkage |

## Sections
10.1 Hierarchical time series · 10.2 Grouped time series · 10.3 Bottom-up · 10.4 Top-down ·
10.5 Middle-out · 10.6 Mapping matrices · 10.7 Optimal reconciliation · 10.8 Exercises

## Methods tested (notes → "Model testing", and `tests/*/test*ch10*`)
| Method | R (`hts`) | Python |
|---|---|---|
| Bottom-up | `method="bu"` | `BottomUp()` · `reconcile_bu()` |
| Top-down, average historical proportions | `"tdgsa"` | `TopDown("average_proportions")` · `td_proportions_gsa()` |
| Top-down, proportions of historical averages | `"tdgsf"` | `TopDown("proportion_averages")` · `td_proportions_gsf()` |
| Top-down, forecast proportions | `"tdfp"` | `TopDown("forecast_proportions")` · `td_forecast_proportions()` |
| Middle-out | `"mo", level=1` | `MiddleOut()` · `middle_out()` |
| OLS / WLS (variance) / WLS (structural) / MinT (shrink) | `"comb"` with `weights=` | `MinTrace(...)` · `reconcile_ols/wls/nseries/mint()` |

Given R's base forecasts, the numpy implementations reproduce **every** `hts` method to ~1e-12.
Data: `visnights` (tourism hierarchy, 27 series), `prison` (grouped, 81 series).

## Run
Open the project in RStudio → `ch10_notes.Rmd` → **Knit** (a few minutes: many ARIMA fits).
Tests: `bash tests/run_tests.sh 10`.
