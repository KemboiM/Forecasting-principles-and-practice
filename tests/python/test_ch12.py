"""Chapter 12 — every model / tool in Python, checked against R where deterministic."""
import json

import numpy as np
import pytest

import fpp
import fpp_ch11 as c11
import fpp_ch12 as c12
from conftest import REF

ref = json.loads((REF / "ch12_reference.json").read_text())


def arr(v):
    return np.array([np.nan if x is None or x == "NA" else x for x in v], dtype=float)


def valid(fc, h):
    m = np.asarray(fc.mean, dtype=float)
    assert m.shape == (h,) and np.all(np.isfinite(m))
    for lv in fc.level:
        assert np.all(fc.lower[lv].to_numpy() <= m + 1e-8) and np.all(m <= fc.upper[lv].to_numpy() + 1e-8)


# ---------------- 12.1 weekly data ----------------
def test_weekly_stlf_and_dhr():
    from statsforecast.models import ARIMA
    gas = fpp.load("gasoline")
    valid(c11.stlf(gas, periods=[52], h=104), 104)
    m = gas.attrs["frequency"]
    mod = ARIMA(order=(0, 1, 2), include_drift=True).fit(gas.to_numpy(), X=c11.fourier(len(gas), m, 13).to_numpy())
    p = mod.predict(h=104, X=c11.fourier(len(gas), m, 13, h=104).to_numpy(), level=[80, 95])
    valid(c11.sf_to_forecast(gas, p, "DHR"), 104)


# ---------------- 12.2 counts ----------------
def test_croston_matches_R():
    pc = fpp.load("productC")
    fc = c12.croston(pc, h=5)
    np.testing.assert_allclose(fc.mean.to_numpy(), ref["croston_mean"], rtol=1e-10)
    np.testing.assert_allclose(fc.fitted.to_numpy(), arr(ref["croston_fitted"]), rtol=1e-10)
    assert c12.croston(pc, h=1, alpha=0.3).mean.iloc[0] == pytest.approx(np.atleast_1d(ref["croston_alpha3"])[0], rel=1e-10)


# ---------------- 12.3 limits ----------------
def test_transformations_keep_limits():
    from statsforecast.models import AutoETS
    eggs = fpp.load("eggs")
    p = AutoETS(season_length=1, model="AAN", damped=False).fit(np.log(eggs.to_numpy())).predict(h=50, level=[80, 95])
    fc = c11.sf_to_forecast(eggs, p, "log ETS", lambda_=0, biasadj=True)
    valid(fc, 50)
    assert np.all(fc.lower[95].to_numpy() > 0)
    q = AutoETS(season_length=1, model="AAN", damped=False).fit(c12.scaled_logit(eggs, 50, 400)).predict(h=50, level=[95])
    for k in ("mean", "lo-95", "hi-95"):
        v = c12.inv_scaled_logit(q[k], 50, 400)
        assert np.all((v > 50) & (v < 400))
    np.testing.assert_allclose(c12.inv_scaled_logit(c12.scaled_logit([60, 200, 390], 50, 400), 50, 400), [60, 200, 390])


# ---------------- 12.4 combinations (all five models) ----------------
def test_forecast_combination_models():
    from statsforecast.models import AutoARIMA, AutoETS, AutoTBATS
    cafe = fpp.load("auscafe")
    tr = fpp.window(cafe, start=2005, end=(2012, 9))
    y, h = tr.to_numpy(), 12
    fcs = [AutoETS(season_length=12).fit(y).predict(h=h)["mean"],
           c11.sf_to_forecast(tr, AutoARIMA(season_length=12).fit(np.log(y)).predict(h=h, level=[95]), "",
                              level=(95,), lambda_=0, biasadj=True).mean.to_numpy(),
           c11.stlf(tr, h=h, lambda_=0, biasadj=True).mean.to_numpy(),
           c11.NNAR(repeats=3, seed=1).fit(tr).forecast(h).mean.to_numpy(),
           AutoTBATS(season_length=[12]).fit(y).predict(h=h)["mean"]]
    comb = np.mean(fcs, axis=0)
    assert comb.shape == (h,) and np.all(np.isfinite(comb))
    assert np.all(np.min(fcs, axis=0) <= comb + 1e-9) and np.all(comb <= np.max(fcs, axis=0) + 1e-9)


# ---------------- 12.5 aggregates ----------------
def test_aggregate_simulation():
    from statsforecast.models import AutoETS
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    g = (fpp.load("gas") / 1000).to_numpy()
    method = AutoETS(season_length=12).fit(g).model_["method"]
    res = ETSModel(g, **c11.ets_spec(method, 12)).fit(disp=False)
    np.random.seed(1)
    sim = np.asarray(res.simulate(6, anchor="end", repetitions=2000)).sum(axis=0)
    assert sim.mean() == pytest.approx(ref["gas_sum6"], rel=0.05)
    lo, hi = np.quantile(sim, [0.025, 0.975])
    assert lo < ref["gas_sum6"] < hi


# ---------------- 12.6 backcasting ----------------
def test_backcast_indices():
    from statsforecast.models import AutoARIMA
    eu = fpp.load("euretail")
    rev = c12.reverse_ts(eu)
    np.testing.assert_allclose(rev.to_numpy(), eu.to_numpy()[::-1])
    mod = AutoARIMA(season_length=4).fit(rev.to_numpy())
    bc = c12.reverse_forecast(c11.sf_to_forecast(rev, mod.predict(h=8, level=[80, 95]), "ARIMA"), eu)
    assert str(bc.mean.index[0]) == "1994Q1" and str(bc.mean.index[-1]) == "1995Q4"
    valid(bc, 8)


# ---------------- 12.8 training / test forecasts ----------------
@pytest.fixture(scope="module")
def cafe_models():
    from statsforecast.models import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    cafe = fpp.load("auscafe")
    training, test = cafe.iloc[:len(cafe) - 61], cafe.iloc[len(cafe) - 61:]
    a = ARIMA(order=(2, 1, 1), seasonal_order=(0, 1, 2), season_length=12).fit(np.log(training.to_numpy()))
    params = np.r_[list(a.model_["coef"].values()), a.model_["sigma2"]]
    res = SARIMAX(np.log(training.to_numpy()), order=(2, 1, 1), seasonal_order=(0, 1, 2, 12)).smooth(params)
    return training, test, res


def test_sarima_matches_R(cafe_models):
    training, test, res = cafe_models
    np.testing.assert_allclose(res.params[:5], ref["cafe_coef"], atol=0.05)
    np.testing.assert_allclose(np.exp(res.forecast(12)), ref["cafe_fc"], rtol=0.01)


def test_hstep_fitted_and_onestep_test(cafe_models):
    training, test, res = cafe_models
    f12 = np.exp(c12.hstep_fitted(res, 12))
    r12 = arr(ref["cafe_fitted12"])
    ok = ~np.isnan(r12) & ~np.isnan(f12)
    ok[:40] = False                           # skip the start-up period (different initialisation)
    np.testing.assert_allclose(f12[ok], r12[ok], rtol=0.02)
    fitted_test = np.exp(res.apply(np.log(test.to_numpy())).fittedvalues)
    rt = arr(ref["cafe_test_fitted"])
    np.testing.assert_allclose(fitted_test[20:], rt[20:], rtol=0.02)


# ---------------- 12.9 missing values and outliers ----------------
def test_supsmu_and_na_interp_match_R():
    gold = fpp.load("gold")
    g = c12.na_interp(gold)
    np.testing.assert_allclose(g.to_numpy(), ref["gold_interp"], rtol=1e-12)
    _, s = c12.supsmu(np.arange(1, len(g) + 1), g.to_numpy())
    np.testing.assert_allclose(s, ref["gold_supsmu"], rtol=1e-9)
    a10 = fpp.load("a10")
    x = a10.copy(); x.attrs = dict(a10.attrs)
    x.iloc[[19, 20, 49, 99, 149, 150, 151]] = np.nan
    np.testing.assert_allclose(c12.na_interp(x).to_numpy(), ref["a10_seasonal_interp"], atol=0.1)


def test_tsoutliers_tsclean_match_R():
    gold = fpp.load("gold")
    out = c12.tsoutliers(gold)
    assert (out["index"] + 1).tolist() == [ref["gold_out_index"]] if np.isscalar(ref["gold_out_index"]) \
        else (out["index"] + 1).tolist() == ref["gold_out_index"]
    np.testing.assert_allclose(out["replacements"], np.atleast_1d(ref["gold_out_repl"]), rtol=1e-10)
    clean = c12.tsclean(gold)
    assert not clean.isna().any()
    np.testing.assert_allclose(clean.to_numpy(), ref["gold_clean"], rtol=1e-10)
    from statsforecast.models import AutoETS
    p = AutoETS(season_length=1).fit(clean.to_numpy()).predict(h=50, level=[80, 95])
    valid(c11.sf_to_forecast(clean, p, "ETS"), 50)


def test_m1_short_series_simple_models():
    import pandas as pd
    from pathlib import Path
    f = Path(__file__).resolve().parents[2] / "Chapter-12-Practical-Forecasting-Issues" / "m1_short_series.csv"
    m1 = pd.read_csv(f)
    assert m1["id"].nunique() == 144
    from statsforecast.models import AutoARIMA
    counts = [len(AutoARIMA(season_length=int(g["frequency"].iloc[0])).fit(g["value"].to_numpy(float)).model_["coef"])
              for _, g in list(m1.groupby("id", sort=False))[:20]]
    assert max(counts) <= 4                    # short series -> very simple models
