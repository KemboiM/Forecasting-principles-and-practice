"""Chapter 11 — every model in Python: complex seasonality, VAR, NNAR, bootstrapping/bagging.
Long series are cut to short windows so the whole file runs in a couple of minutes."""
import json

import numpy as np
import pytest

import fpp
import fpp_ch11 as c11
from conftest import REF

ref = json.loads((REF / "ch11_reference.json").read_text())


def valid(fc, h):
    m = np.asarray(fc.mean, dtype=float)
    assert m.shape == (h,) and np.all(np.isfinite(m))
    for lv in fc.level:
        lo, hi = fc.lower[lv].to_numpy(), fc.upper[lv].to_numpy()
        assert np.all(lo <= m + 1e-8) and np.all(m <= hi + 1e-8)
    if len(fc.level) == 2:
        assert np.all(fc.lower[95].to_numpy() <= fc.lower[80].to_numpy() + 1e-8)


# ---------------- Fourier terms (exact match with forecast::fourier) ----------------
def test_fourier_matches_R():
    F = c11.fourier(27716, [169, 845], [10, 10])
    assert list(F.columns) == ref["calls_cols"] and F.shape[1] == 36
    np.testing.assert_allclose(F.iloc[:5].to_numpy(), ref["calls_first"], atol=1e-10)
    np.testing.assert_allclose(c11.fourier(27716, [169, 845], [10, 10], h=5).to_numpy(), ref["calls_h"], atol=1e-9)
    gas = fpp.load("gasoline")
    np.testing.assert_allclose(c11.fourier(len(gas), gas.attrs["frequency"], 3).iloc[:5].to_numpy(),
                               ref["gas_first"], atol=1e-10)
    assert c11.fourier(17520, [48, 336, 17520], [10, 10, 0]).shape[1] == ref["elec_ncol"]


# ---------------- Complex seasonality models ----------------
@pytest.fixture(scope="module")
def calls_window():
    calls = fpp.load("calls")
    w = calls.iloc[-6 * 169:]
    w.attrs = dict(calls.attrs)
    return w


def test_mstl_stl_ets(calls_window):
    from statsforecast.models import MSTL, AutoETS
    m = MSTL(season_length=[169, 845], trend_forecaster=AutoETS(model="ZZN")).fit(calls_window.to_numpy())
    assert {"trend", "seasonal169", "seasonal845", "remainder"} <= set(m.model_.columns)
    valid(c11.sf_to_forecast(calls_window, m.predict(h=169, level=[80, 95]), "STL+ETS"), 169)


def test_dynamic_harmonic_regression(calls_window):
    d = c11.DHR(order=(1, 1, 1), lambda_=0).fit(calls_window, c11.fourier(len(calls_window), [169, 845], [5, 5]))
    fc = d.forecast(c11.fourier(len(calls_window), [169, 845], [5, 5], h=169))
    valid(fc, 169)
    assert np.all(fc.mean > 0)            # log transformation keeps forecasts positive


def test_dhr_with_temperature_covariates():
    e = fpp.load("elecdemand").iloc[-3 * 336:]
    def X(temp, n, h=None):
        F = c11.fourier(n, [48, 336], [5, 5], h=h)
        F["heating"] = np.asarray(temp); F["cooling"] = np.maximum(np.asarray(temp), 18)
        return F
    tr, te = e.iloc[:-96], e.iloc[-96:]
    d = c11.DHR(order=(2, 1, 1)).fit(tr["Demand"], X(tr["Temperature"], len(tr)))
    valid(d.forecast(X(te["Temperature"], len(tr), h=96)), 96)


def test_tbats():
    from statsforecast.models import AutoTBATS
    a10 = fpp.load("a10")
    m = AutoTBATS(season_length=[12]).fit(a10.to_numpy())
    valid(c11.sf_to_forecast(a10, m.predict(h=24, level=[80, 95]), "TBATS"), 24)


def test_stlf():
    valid(c11.stlf(fpp.load("a10"), h=24, lambda_=0, biasadj=True), 24)


# ---------------- VAR (exact match with vars::VAR) ----------------
def test_var_matches_R():
    from statsmodels.tsa.api import VAR
    us = fpp.load("uschange")[["Consumption", "Income"]].to_numpy()
    mod = VAR(us)
    sel = mod.select_order(8, trend="c").selected_orders
    assert [sel["aic"], sel["hqic"], sel["bic"], sel["fpe"]] == ref["var_selection"]
    stats_ = [mod.fit(p, trend="c").test_whiteness(nlags=10, adjusted=False).test_statistic for p in (1, 2, 3)]
    np.testing.assert_allclose(stats_, ref["var_serial"], rtol=1e-6)
    r3 = mod.fit(3, trend="c")
    np.testing.assert_allclose(r3.forecast(us[-3:], 8)[:, 0], ref["var3_fc_consumption"], rtol=1e-6)
    m, lo, hi = r3.forecast_interval(us[-3:], 8, alpha=0.05)
    assert np.all(lo < m) and np.all(m < hi)


# ---------------- NNAR ----------------
def test_ar_order_matches_R():
    assert c11.ar_order_yw(np.log(fpp.load("sunspotarea").to_numpy())) == ref["ar_sunspot_log"]
    assert c11.ar_order_yw(fpp.load("lynx").to_numpy()) == ref["ar_lynx"]


def test_nnar():
    sun = fpp.load("sunspotarea")
    nn = c11.NNAR(lambda_=0, repeats=5, seed=1).fit(sun)
    assert nn.method == ref["nnar_method"]                      # NNAR(10,6)
    fc = nn.forecast(h=10, PI=True, npaths=100)
    valid(fc, 10)
    assert np.all(fc.mean > 0)
    sims = nn.simulate(10, npaths=3)
    assert sims.shape == (3, 10) and np.all(np.isfinite(sims))
    seasonal = c11.NNAR(repeats=3, seed=1).fit(fpp.load("ausbeer"))
    assert seasonal.method.startswith("NNAR(") and "[4]" in seasonal.method
    valid(seasonal.forecast(8), 8)


# ---------------- Bootstrapping and bagging ----------------
def test_bootstrap_and_bagging():
    debit = fpp.load("debitcards")
    assert fpp.box_cox_lambda(debit, lower=0, upper=1) == pytest.approx(ref["lambda_debit_01"], abs=2e-3)
    bs = c11.bld_mbb_bootstrap(debit, 5, seed=1)
    assert len(bs) == 5 and all(len(b) == len(debit) for b in bs)
    np.testing.assert_allclose(bs[0].to_numpy(), debit.to_numpy())
    assert all(np.all(b.to_numpy() > 0) for b in bs)
    assert all(abs(b.mean() - debit.mean()) / debit.mean() < 0.1 for b in bs)
    bag = c11.bagged_ets(debit, h=12, n=5, seed=1)
    assert bag.mean.shape == (12,) and np.all(np.isfinite(bag.mean))
    assert np.all(bag.lower[100].to_numpy() <= bag.mean.to_numpy() + 1e-8)
    path = c11.simulate_ets_path(debit, 12, np.random.default_rng(1))
    assert path.shape == (12,) and np.all(np.isfinite(path))
