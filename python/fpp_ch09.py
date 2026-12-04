"""
fpp_ch09.py -- helpers for Chapter 9 (Dynamic regression models) of
"Forecasting: Principles and Practice" (2nd ed.), Hyndman & Athanasopoulos.

* fourier()        -> identical to forecast::fourier() (same columns, same names, same numbers)
* sf_forecast()    -> wrap a fitted statsforecast ARIMA/AutoARIMA as an fpp.Forecast
                      (with optional Box-Cox back-transformation, like lambda= in R)
* reg_errors()     -> regression errors eta_t  (R: residuals(fit, type = "regression"))
* arima_label()    -> "Regression with ARIMA(p,d,q)(P,D,Q)[m] errors" style label
* lag_matrix()     -> lagged copies of a predictor (R: stats::lag(x, -k)), NaN-padded
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

import fpp


def fourier(n: int, period, K, h: Optional[int] = None) -> pd.DataFrame:
    """Fourier terms exactly as forecast::fourier(x, K, h).

    n      : length of the training series (times = 1..n)
    period : seasonal period, or list of periods (msts)
    K      : number of sin/cos pairs (or list, one per period)
    h      : if given, return the future terms for times n+1..n+h
    """
    periods = list(np.atleast_1d(period).astype(float))
    Ks = list(np.atleast_1d(K).astype(int))
    if len(periods) != len(Ks):
        raise ValueError("Number of periods does not match number of orders")
    times = np.arange(1, n + 1) if h is None else n + np.arange(1, h + 1)
    p, labels = [], []
    for per, k in zip(periods, Ks):
        if 2 * k > per:
            raise ValueError("K must be not be greater than period/2")
        for j in range(1, k + 1):
            p.append(j / per)
            labels += [f"S{j}-{round(per)}", f"C{j}-{round(per)}"]
    # drop duplicated frequencies (as R does)
    keep, seen, lab2 = [], set(), []
    for i, v in enumerate(p):
        key = round(v, 12)
        if key in seen:
            continue
        seen.add(key)
        keep.append(v)
        lab2 += labels[2 * i:2 * i + 2]
    cols = {}
    for j, v in enumerate(keep):
        if abs(2 * v - round(2 * v)) > np.finfo(float).eps:
            cols[lab2[2 * j]] = np.sin(np.pi * 2 * v * times)
        cols[lab2[2 * j + 1]] = np.cos(np.pi * 2 * v * times)
    return pd.DataFrame(cols)


def _future_index(y: pd.Series, h: int) -> pd.Index:
    return fpp._future_index(y, h)


def sf_forecast(model, y: pd.Series, h: int, X_future=None, level=(80, 95),
                lambda_: Optional[float] = None, method: Optional[str] = None,
                X=None) -> "fpp.Forecast":
    """Turn a *fitted* statsforecast model (fitted on y, or on BoxCox(y) if lambda_) into an fpp.Forecast.

    Point forecasts and interval limits are back-transformed with inv_box_cox when lambda_ is given
    (same as R's forecast(..., lambda=) without bias adjustment).
    """
    lv = list(level)
    kw = {"h": h, "level": lv}
    if X_future is not None:
        kw["X"] = np.asarray(X_future, dtype=float)
    p = model.predict(**kw)
    idx = _future_index(y, h)
    back = (lambda v: fpp.inv_box_cox(v, lambda_)) if lambda_ is not None else (lambda v: np.asarray(v))
    mean = pd.Series(back(p["mean"]), index=idx, name="mean")
    lower = pd.DataFrame({l: back(p[f"lo-{l}"]) for l in lv}, index=idx)
    upper = pd.DataFrame({l: back(p[f"hi-{l}"]) for l in lv}, index=idx)
    try:
        fit_in = model.predict_in_sample()["fitted"]
        fitted = pd.Series(back(fit_in), index=y.index)
    except Exception:
        fitted = pd.Series(np.nan, index=y.index)
    resid = pd.Series(np.asarray(model.model_["residuals"], dtype=float), index=y.index) \
        if "residuals" in getattr(model, "model_", {}) else y - fitted
    return fpp.Forecast(method or arima_label(model), y, mean, lower, upper, fitted, resid, tuple(lv))


def arima_label(model) -> str:
    """R-style description of a statsforecast ARIMA fit."""
    from statsforecast.arima import arima_string
    try:
        return arima_string(model.model_)
    except Exception:
        return "ARIMA"


def arima_order(model):
    """(p, d, q, P, D, Q, m) of a statsforecast ARIMA fit (R: arimaorder())."""
    a = model.model_["arma"]  # p, q, P, Q, m, d, D
    return dict(p=a[0], d=a[5], q=a[1], P=a[2], D=a[6], Q=a[3], m=a[4])


def coefs(model) -> pd.Series:
    """Estimated coefficients of a statsforecast ARIMA fit as a Series."""
    return pd.Series({k: float(v) for k, v in model.model_["coef"].items()})


def reg_errors(model, y, X=None) -> np.ndarray:
    """eta_t = y_t - (intercept + drift*t + X b): the regression errors (R: type='regression')."""
    c = model.model_["coef"]
    y = np.asarray(y, dtype=float)
    fit = np.zeros_like(y)
    if "intercept" in c:
        fit += c["intercept"]
    if "drift" in c:
        fit += c["drift"] * np.arange(1, len(y) + 1)
    if X is not None:
        Xa = np.asarray(X, dtype=float)
        if Xa.ndim == 1:
            Xa = Xa[:, None]
        b = [v for k, v in c.items() if k.startswith("ex_")]
        fit += Xa @ np.asarray(b)
    return y - fit


def lag_matrix(x, lags: Sequence[int], names: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Columns x_t, x_{t-1}, ... (NaN where unavailable), like cbind(stats::lag(x, -k))."""
    x = pd.Series(np.asarray(x, dtype=float))
    out = pd.DataFrame({(names[i] if names else f"lag{k}"): x.shift(k) for i, k in enumerate(lags)})
    return out


def arma_df(model) -> int:
    """Number of ARMA parameters p+q+P+Q -- the 'model df' forecast::checkresiduals() uses for ARIMA fits."""
    o = arima_order(model)
    return int(o["p"] + o["q"] + o["P"] + o["Q"])


def cv_lm(fit) -> pd.Series:
    """forecast::CV() for a statsmodels OLS fit: CV (leave-one-out), AIC, AICc, BIC, AdjR2 -- R's definitions."""
    res = np.asarray(fit.resid, dtype=float)
    n = len(res)
    k = int(fit.df_model)                       # number of predictors (excluding intercept)
    h = fit.get_influence().hat_matrix_diag
    cv = float(np.mean((res / (1 - h)) ** 2))
    sse = float(np.sum(res ** 2))
    aic = n * np.log(sse / n) + 2 * (k + 2)
    aicc = aic + 2 * (k + 2) * (k + 3) / (n - k - 3)
    bic = aic + (k + 2) * (np.log(n) - 2)
    return pd.Series({"CV": cv, "AIC": aic, "AICc": aicc, "BIC": bic, "AdjR2": float(fit.rsquared_adj)})
