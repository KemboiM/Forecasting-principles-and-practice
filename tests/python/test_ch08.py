"""Chapter 8 (ARIMA models): every model used in the notes and exercises, in Python,
checked against R reference values (tests/reference/ch08_reference.json)."""
import json

import numpy as np
import pandas as pd
import pytest

import fpp
import fpp_ch08 as c8
from conftest import REF

pytestmark = pytest.mark.filterwarnings("ignore:possible convergence problem")
ref = json.loads((REF / "ch08_reference.json").read_text())


def valid(fc, h):
    m = fc.mean.to_numpy()
    assert m.shape == (h,) and np.all(np.isfinite(m))
    for lv in fc.level:
        lo, hi = fc.lower[lv].to_numpy(), fc.upper[lv].to_numpy()
        assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))
        assert np.all(lo <= m + 1e-8) and np.all(m <= hi + 1e-8)
    if len(fc.level) == 2:
        assert np.all(fc.lower[95].to_numpy() <= fc.lower[80].to_numpy() + 1e-8)


def same_as_R(mod, r, h, rtol_coef=1e-2, atol_coef=5e-3, rtol_fc=2e-3):
    np.testing.assert_allclose(c8.coefs(mod).to_numpy(), r["coef"], rtol=rtol_coef, atol=atol_coef)
    assert mod.model_["aicc"] == pytest.approx(r["aicc"], abs=0.05)
    fc = c8.as_forecast(mod, h)
    valid(fc, h)
    np.testing.assert_allclose(fc.mean.to_numpy(), r["mean"], rtol=rtol_fc)
    np.testing.assert_allclose(fc.lower[95].to_numpy(), r["lo95"], rtol=5e-3)
    np.testing.assert_allclose(fc.upper[95].to_numpy(), r["hi95"], rtol=5e-3)
    return fc


# ---------------------------------------------------------------- 8.1 stationarity
def test_kpss_and_ndiffs_match_R():
    goog = fpp.load("goog")
    assert c8.kpss(goog)["test-statistic"] == pytest.approx(ref["kpss_goog"], rel=1e-6)
    assert c8.kpss(c8.diff(goog))["test-statistic"] == pytest.approx(ref["kpss_dgoog"], rel=1e-6)
    assert c8.ndiffs(goog) == ref["ndiffs_goog"]
    lu = np.log(fpp.load("usmelec"))
    lu.attrs = dict(fpp.load("usmelec").attrs)
    assert c8.nsdiffs(lu) == ref["nsdiffs_lusmelec"]
    assert c8.ndiffs(c8.diff(lu, 12)) == ref["ndiffs_sdlusmelec"]
    assert c8.ndiffs(fpp.load("wmurders")) == ref["ndiffs_wmurders"]
    assert c8.ndiffs(fpp.load("ibmclose")) == ref["ndiffs_ibm"]


def test_random_walk_models_forecast():
    goog200 = fpp.load("goog200")
    valid(c8.as_forecast(c8.arima(goog200, (0, 1, 0)), 40), 40)
    fc = c8.as_forecast(c8.arima(goog200, (0, 1, 0), include_drift=True), 40)
    valid(fc, 40)
    # ARIMA(0,1,0) with drift == drift method (point forecasts)
    np.testing.assert_allclose(fc.mean.to_numpy(), fpp.rwf(goog200, h=40, drift=True).mean.to_numpy(), rtol=1e-6)


# ---------------------------------------------------------------- 8.3/8.4 AR and MA
def test_simulated_ar_ma_recovered():
    from statsmodels.tsa.arima_process import ArmaProcess
    np.random.seed(0)
    y = 20 + ArmaProcess(ar=[1, -1.3, 0.7], ma=[1]).generate_sample(nsample=2000, burnin=200)
    fit = c8.arima(pd.Series(y), (2, 0, 0))
    cf = c8.coefs(fit)
    assert cf["ar1"] == pytest.approx(1.3, abs=0.05) and cf["ar2"] == pytest.approx(-0.7, abs=0.05)
    assert cf["intercept"] == pytest.approx(20, abs=0.3)
    y = ArmaProcess(ar=[1], ma=[1, 0.8]).generate_sample(nsample=2000)
    assert c8.coefs(c8.arima(pd.Series(y), (0, 0, 1)))["ma1"] == pytest.approx(0.8, abs=0.06)


# ---------------------------------------------------------------- 8.5-8.7 non-seasonal
def test_uschange_arima300_matches_R():
    cons = fpp.load("uschange")["Consumption"]
    cons.attrs = dict(fpp.load("uschange").attrs)
    same_as_R(c8.arima(cons, (3, 0, 0)), ref["us300"], 8)


def test_auto_arima_orders_match_R_nonseasonal():
    us = fpp.load("uschange")
    cons = us["Consumption"]
    cons.attrs = dict(us.attrs)
    assert c8.orders(c8.auto_arima(cons, seasonal=False, stepwise=False, approximation=False))[:3] == tuple(ref["auto_us_exh"])
    assert c8.orders(c8.auto_arima(cons, seasonal=False))[:3] == tuple(ref["auto_us_ns"])
    assert c8.orders(c8.auto_arima(fpp.load("wmurders")))[:3] == tuple(ref["auto_wm"])
    assert c8.orders(c8.auto_arima(fpp.load("austa")))[:3] == tuple(ref["auto_austa"])
    mc = fpp.load("mcopper")
    assert c8.orders(c8.auto_arima(mc, lambda_=fpp.box_cox_lambda(mc)))[:3] == tuple(ref["auto_mcopper"])


def test_eeadj_stl_close_to_R_and_auto_orders():
    eeadj = c8.stl_periodic_adj(fpp.load("elecequip"))
    np.testing.assert_allclose(eeadj.to_numpy(), ref["eeadj"], atol=0.1)
    assert c8.orders(c8.auto_arima(eeadj, approximation=False))[:3] == tuple(ref["auto_eeadj_noapprox"])
    assert c8.orders(c8.auto_arima(eeadj))[:3] == tuple(ref["auto_eeadj_default"])
    fit = c8.arima(eeadj, (3, 1, 1))
    valid(c8.as_forecast(fit, 24), 24)
    lb = c8.check(fit, plot=False)
    assert lb["p-value"] > 0.05


def test_forecast_by_hand_matches_forecast():
    wm = fpp.load("wmurders")
    fit = c8.arima(wm, (0, 2, 2))
    th = c8.coefs(fit); y = wm.to_numpy(); e = c8.residuals(fit).to_numpy()
    f1 = 2 * y[-1] - y[-2] + th["ma1"] * e[-1] + th["ma2"] * e[-2]
    f2 = 2 * f1 - y[-1] + th["ma2"] * e[-1]
    f3 = 2 * f2 - f1
    np.testing.assert_allclose([f1, f2, f3], c8.as_forecast(fit, 3).mean.to_numpy(), rtol=1e-8)
    same_as_R(fit, ref["wm022"], 3)


@pytest.mark.parametrize("key,data,order,kw,h", [
    ("sheep", "sheep", (3, 1, 0), {}, 3),
    ("bicoal", "bicoal", (4, 0, 0), {}, 3),
    ("austa011d", "austa", (0, 1, 1), {"include_drift": True}, 10),
    ("austa213", "austa", (2, 1, 3), {"include_drift": True}, 10),
])
def test_exercise_fixed_models_match_R(key, data, order, kw, h):
    same_as_R(c8.arima(fpp.load(data), order, **kw), ref[key], h)


def test_oil_ets_ann_equals_arima011():
    from statsforecast.models import AutoETS
    oil2 = fpp.window(fpp.load("oil"), start=1965)
    a = c8.arima(oil2, (0, 1, 1))
    same_as_R(a, ref["oil011"], 5)
    e = AutoETS(model="ANN").fit(oil2.to_numpy())
    np.testing.assert_allclose(e.predict(h=5)["mean"], c8.as_forecast(a, 5).mean.to_numpy(), rtol=0.01)


# ---------------------------------------------------------------- 8.9 seasonal
def test_euretail_seasonal_arima_matches_R():
    eu = fpp.load("euretail")
    same_as_R(c8.arima(eu, (0, 1, 3), (0, 1, 1)), ref["eu013"], 12)
    auto = c8.auto_arima(eu, stepwise=False, approximation=False)
    assert c8.orders(auto)[:6] == tuple(ref["auto_eu_exh"])


def test_h02_log_seasonal_arima_matches_R():
    h02 = fpp.load("h02")
    fit = c8.arima(h02, (3, 0, 1), (0, 1, 2), lambda_=0)
    same_as_R(fit, ref["h02"], 24)
    assert c8.orders(c8.auto_arima(h02, lambda_=0))[:6] == tuple(ref["auto_h02"])


def test_cement_drift_model_and_auto_selection():
    train = fpp.window(fpp.load("qcement"), start=1988, end=(2007, 4))
    same_as_R(c8.arima(train, (1, 0, 1), (2, 1, 1), include_drift=True), ref["cement"], 8)
    valid(c8.as_forecast(c8.auto_arima(train), 25), 25)   # Python picks another seasonal model (documented)
    valid(c8.ets_forecast(train, 25), 25)


def test_hsales_and_austourists():
    same_as_R(c8.arima(fpp.load("hsales"), (1, 0, 0), (0, 1, 1), include_drift=True), ref["hsales"], 24)
    assert c8.orders(c8.auto_arima(fpp.load("austourists")))[:6] == tuple(ref["auto_austourists"])


def test_stlf_arima_and_ets_forecasts():
    hs = fpp.load("hsales")
    fc = c8.stlf_arima(hs, 24)
    valid(fc, 24)
    valid(c8.ets_forecast(hs, 24), 24)


# ---------------------------------------------------------------- 8.10 ARIMA vs ETS
def test_tscv_air_ets_vs_arima():
    air = fpp.window(fpp.load("ausair"), start=1990)
    e1 = fpp.tsCV(air, lambda x, h: c8.ets_forecast(x, h), h=1)
    e2 = fpp.tsCV(air, lambda x, h: c8.as_forecast(c8.auto_arima(x), h), h=1)
    mse = [np.nanmean(e1.to_numpy() ** 2), np.nanmean(e2.to_numpy() ** 2)]
    assert np.all(np.isfinite(mse))
    assert mse[0] < mse[1]                       # ETS wins, as in R
    assert mse[0] == pytest.approx(ref["tscv_air"][0], rel=0.25)
    assert mse[1] == pytest.approx(ref["tscv_air"][1], rel=0.25)
