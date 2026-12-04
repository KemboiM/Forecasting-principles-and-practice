# Chapter 11 — Advanced forecasting methods

Following Chapter 11 of *Forecasting: Principles and Practice* (2nd ed.) by
Rob J Hyndman & George Athanasopoulos — <https://otexts.com/fpp2/>.

| File | What it is |
|---|---|
| `ch11_notes.Rmd` | Section-by-section notes (11.1–11.4), every step in **R** and **Python** |
| `ch11_exercises.Rmd` | Exercises 11.5 (all three, every part) in R and Python |
| `ch11_notes_python.ipynb`, `ch11_exercises_python.ipynb` | Python-only versions (auto-generated) |

Python helpers for this chapter: `python/fpp_ch11.py` (Fourier terms, two-stage dynamic harmonic
regression, NNAR, block bootstrap, bagged ETS, `stlf`, STL with R's defaults).

## Sections
11.1 Complex seasonality · 11.2 Vector autoregressions · 11.3 Neural network models ·
11.4 Bootstrapping and bagging · 11.5 Exercises

## Models tested (notes → "Model testing" section, and `tests/*/test*ch11*`)
| Model | Data | R | Python |
|---|---|---|---|
| MSTL / STL + ETS | `calls` | `mstl()`, `stlf()` | `statsforecast MSTL` |
| Dynamic harmonic regression (multiple periods) | `calls` | `Arima(xreg = fourier(K = c(10,10)))` | `fpp_ch11.DHR` (two-stage) |
| DHR with temperature covariates | `elecdemand` | `Arima(xreg = cbind(fourier, heating, cooling))` | `fpp_ch11.DHR` |
| TBATS | `calls`, `gasoline`, retail | `tbats()` | `statsforecast AutoTBATS` |
| VAR(1), VAR(2), VAR(3) | `uschange` | `vars::VAR`, `VARselect`, `serial.test` | `statsmodels VAR` (identical numbers) |
| NNAR(p,P,k) | `sunspotarea`, `lynx`, `ausbeer`, retail | `nnetar()` | `fpp_ch11.NNAR` (scikit-learn MLP ×20) |
| Bootstrapped series, simulated intervals, bagged ETS | `debitcards` | `bld.mbb.bootstrap`, `baggedETS` | `fpp_ch11.bld_mbb_bootstrap`, `bagged_ets` |

## Notes
* Very long series: the book's `auto.arima()` searches take a very long time on 17,000–28,000
  observations, so the ARIMA orders the book reports are fixed; slow R chunks use `cache=TRUE`.
* Python dynamic harmonic regression is estimated in two stages (OLS, then ARIMA on the residuals)
  because a joint ML fit takes ~8 minutes per model in statsmodels.
* The bootstrap prediction-interval example uses 100 bootstrapped series instead of the book's 1,000.
* Exercises 1 and 3 need `data/external/retail.xlsx` (downloaded automatically, or save it from
  <https://otexts.com/fpp2/extrafiles/retail.xlsx>).

## Run
Open `Forecasting-principles-and-practice.Rproj` in RStudio → open `ch11_notes.Rmd` → **Knit**.
Tests: `bash tests/run_tests.sh 11`.
