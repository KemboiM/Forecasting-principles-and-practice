"""
fpp_ch12.py -- Python helpers for Chapter 12 (Some practical forecasting issues) of
"Forecasting: Principles and Practice" (2nd ed.) by Hyndman & Athanasopoulos.

    croston()                 -> forecast::croston (intermittent demand)
    supsmu()                  -> stats::supsmu (Friedman's super smoother, port of the Fortran code)
    na_interp()               -> forecast::na.interp (linear, or STL-based for seasonal data)
    tsoutliers(), tsclean()   -> forecast::tsoutliers / tsclean
    scaled_logit(), inv_scaled_logit() -> keep forecasts inside (a, b)
    reverse_ts(), reverse_forecast()   -> backcasting (Section 12.6)
    hstep_fitted()            -> fitted(model, h=) for a statsmodels SARIMAX result
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

import fpp


# -----------------------------------------------------------------------------
# Croston's method
# -----------------------------------------------------------------------------
def _ses_simple(x, alpha):
    level = x[0]
    for v in x[1:]:
        level = alpha * v + (1 - alpha) * level
    return level


def _croston_point(x, alpha):
    x = np.asarray(x, dtype=float)
    pos = np.flatnonzero(x > 0)
    if len(pos) == 0:
        return 0.0
    y = x[pos]
    tt = np.diff(np.r_[0, pos + 1])
    if len(y) == 1 and len(tt) == 1:
        return y[0] / tt[0]
    if len(y) <= 1 or len(tt) <= 1:
        return np.nan
    return _ses_simple(y, alpha) / _ses_simple(tt, alpha)


def croston(y, h: int = 10, alpha: float = 0.1) -> fpp.Forecast:
    """forecast::croston: SES (initial='simple') on non-zero demands and on inter-demand
    intervals; forecast = demand forecast / interval forecast. Fitted values are one-step
    forecasts recomputed on each expanding window (as in R)."""
    x = np.asarray(y, dtype=float)
    f = _croston_point(x, alpha)
    fits = np.full(len(x), np.nan)
    for i in range(1, len(x)):
        fits[i] = _croston_point(x[:i], alpha)
    idx = fpp._future_index(y, h)
    empty = pd.DataFrame(index=idx)
    return fpp.Forecast("Croston's method", y, pd.Series(np.repeat(f, h), index=idx), empty, empty,
                        pd.Series(fits, index=y.index), pd.Series(x - fits, index=y.index), ())


# -----------------------------------------------------------------------------
# Friedman's super smoother (port of R's stats::supsmu Fortran routine, span="cv", bass=0)
# -----------------------------------------------------------------------------
def _smooth(x, y, w, span, iper, vsmlsq):
    n = len(x)
    smo = np.zeros(n)
    acvr = np.zeros(n)
    xm = ym = var = cvar = fbw = 0.0
    jper = abs(iper)
    ibw = int(0.5 * span * n + 0.5)
    if ibw < 2:
        ibw = 2
    it = 2 * ibw + 1
    if it > n:
        it = n
    for i in range(1, it + 1):
        j = i
        xti = x[j - 1]
        if jper == 2:
            j = i - ibw - 1
            if j < 1:
                j = n + j
                xti = x[j - 1] - 1.0
            else:
                xti = x[j - 1]
        wt = w[j - 1]
        fbo = fbw
        fbw += wt
        if fbw > 0:
            xm = (fbo * xm + wt * xti) / fbw
            ym = (fbo * ym + wt * y[j - 1]) / fbw
        tmp = 0.0
        if fbo > 0:
            tmp = fbw * wt * (xti - xm) / fbo
        var += tmp * (xti - xm)
        cvar += tmp * (y[j - 1] - ym)
    for j in range(1, n + 1):
        out = j - ibw - 1
        inn = j + ibw
        if jper == 2 or (out >= 1 and inn <= n):
            if out < 1:
                out = n + out
                xto = x[out - 1] - 1.0
                xti = x[inn - 1]
            elif inn > n:
                inn = inn - n
                xti = x[inn - 1] + 1.0
                xto = x[out - 1]
            else:
                xto = x[out - 1]
                xti = x[inn - 1]
            wt = w[out - 1]
            fbo = fbw
            fbw -= wt
            tmp = 0.0
            if fbw > 0:
                tmp = fbo * wt * (xto - xm) / fbw
            var -= tmp * (xto - xm)
            cvar -= tmp * (y[out - 1] - ym)
            if fbw > 0:
                xm = (fbo * xm - wt * xto) / fbw
                ym = (fbo * ym - wt * y[out - 1]) / fbw
            wt = w[inn - 1]
            fbo = fbw
            fbw += wt
            if fbw > 0:
                xm = (fbo * xm + wt * xti) / fbw
                ym = (fbo * ym + wt * y[inn - 1]) / fbw
            tmp = 0.0
            if fbo > 0:
                tmp = fbw * wt * (xti - xm) / fbo
            var += tmp * (xti - xm)
            cvar += tmp * (y[inn - 1] - ym)
        a = cvar / var if var > vsmlsq else 0.0
        smo[j - 1] = a * (x[j - 1] - xm) + ym
        if iper > 0:
            hh = 1.0 / fbw if fbw > 0 else 0.0
            if var > vsmlsq:
                hh += (x[j - 1] - xm) ** 2 / var
            acvr[j - 1] = 0.0
            a = 1.0 - w[j - 1] * hh
            if a > 0:
                acvr[j - 1] = abs(y[j - 1] - smo[j - 1]) / a
            elif j > 1:
                acvr[j - 1] = acvr[j - 2]
    # average over tied x values
    j = 0
    while j < n:
        j0 = j
        sy = smo[j] * w[j]
        fbw = w[j]
        while j < n - 1 and x[j + 1] <= x[j]:
            j += 1
            sy += w[j] * smo[j]
            fbw += w[j]
        if j > j0:
            smo[j0: j + 1] = sy / fbw if fbw > 0 else 0.0
        j += 1
    return smo, acvr


def supsmu(x, y, w=None):
    """Friedman's SuperSmoother with cross-validated span (R: supsmu(x, y))."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    n = len(x)
    w = np.ones(n) if w is None else np.asarray(w, dtype=float)[o]
    spans = (0.05, 0.2, 0.5)
    sml, eps = 1e-7, 1e-3
    if x[-1] <= x[0]:
        return x, np.repeat(np.sum(w * y) / np.sum(w), n)
    i = n // 4
    jj = 3 * i
    scale = x[jj - 1] - x[i - 1]
    while scale <= 0:
        if jj < n:
            jj += 1
        if i > 1:
            i -= 1
        scale = x[jj - 1] - x[i - 1]
    vsmlsq = (eps * scale) ** 2
    jper = 1
    sc = np.zeros((n, 7))
    for k in range(3):
        sc[:, 2 * k], sc[:, 6] = _smooth(x, y, w, spans[k], jper, vsmlsq)
        sc[:, 2 * k + 1], _ = _smooth(x, sc[:, 6], w, spans[1], -jper, vsmlsq)
    for j in range(n):
        resmin = 1e20
        for k in range(3):
            if sc[j, 2 * k + 1] < resmin:
                resmin = sc[j, 2 * k + 1]
                sc[j, 6] = spans[k]
    sc[:, 1], _ = _smooth(x, sc[:, 6], w, spans[1], -jper, vsmlsq)
    for j in range(n):
        sc[j, 1] = min(max(sc[j, 1], spans[0]), spans[2])
        f = sc[j, 1] - spans[1]
        if f >= 0:
            f = f / (spans[2] - spans[1])
            sc[j, 3] = (1 - f) * sc[j, 2] + f * sc[j, 4]
        else:
            f = -f / (spans[1] - spans[0])
            sc[j, 3] = (1 - f) * sc[j, 2] + f * sc[j, 0]
    smo, _ = _smooth(x, sc[:, 3], w, spans[0], -jper, vsmlsq)
    return x, smo


# -----------------------------------------------------------------------------
# Missing values and outliers
# -----------------------------------------------------------------------------
def _mstl_robust(x, m):
    from fpp_ch11 import stl_r
    return stl_r(x, m, 11, robust=True)          # R: mstl(x, robust = TRUE) -> stl(s.window = 11)


def na_interp(y, lambda_: Optional[float] = None, linear: Optional[bool] = None):
    """forecast::na.interp. Linear interpolation for non-seasonal data; for seasonal data a
    Fourier + polynomial regression fills the gaps, a robust STL is computed and the seasonally
    adjusted series is linearly interpolated, then the seasonal component is added back."""
    x = np.asarray(y, dtype=float).copy()
    miss = np.isnan(x)
    if not miss.any():
        return y.copy()
    m = int(round(fpp.frequency(y))) if hasattr(y, "attrs") else 1
    if linear is None:
        linear = m <= 1 or (~miss).sum() <= 2 * m
    rng = np.nanmin(x), np.nanmax(x)
    if lambda_ is not None:
        x = fpp.box_cox(x, lambda_)
    tt = np.arange(1, len(x) + 1)
    idx = tt[~miss]
    if linear:
        x = np.interp(tt, idx, x[~miss])
    else:
        from numpy.polynomial import polynomial as P  # noqa: F401
        from fpp_ch11 import fourier
        K = min(m // 2, 5)
        F = fourier(len(x), m, K).to_numpy()
        deg = int(min(max(len(x) // 10, 1), 6))
        tz = (tt - tt.mean()) / tt.std()
        poly = np.column_stack([tz ** d for d in range(1, deg + 1)])
        X = np.column_stack([np.ones(len(x)), F, poly])
        beta, *_ = np.linalg.lstsq(X[~miss], x[~miss], rcond=None)
        x[miss] = (X @ beta)[miss]
        fit = _mstl_robust(x, m)
        sa = x - fit.seasonal
        sa_i = np.interp(tt, idx, sa[~miss])
        x[miss] = sa_i[miss] + np.asarray(fit.seasonal)[miss]
    if lambda_ is not None:
        x = fpp.inv_box_cox(x, lambda_)
    d = rng[1] - rng[0]
    if not linear and (x.max() > rng[1] + 0.5 * d or x.min() < rng[0] - 0.5 * d):
        return na_interp(y, lambda_=lambda_, linear=True)
    out = pd.Series(x, index=y.index, name=getattr(y, "name", None))
    out.attrs = dict(getattr(y, "attrs", {}))
    return out


def tsoutliers(y, iterate: int = 2, lambda_: Optional[float] = None) -> dict:
    """forecast::tsoutliers: residuals from a super-smoother fit (after removing strong
    seasonality) outside Q1 - 3*IQR .. Q3 + 3*IQR are outliers; replacements by na_interp.
    Returns dict(index=<0-based positions>, replacements=<values>)."""
    x = pd.Series(np.asarray(y, dtype=float), index=y.index)
    x.attrs = dict(getattr(y, "attrs", {}))
    n = len(x)
    m = int(round(fpp.frequency(y)))
    miss = x.isna().to_numpy()
    xx = na_interp(x, lambda_=lambda_).to_numpy() if miss.any() else x.to_numpy().copy()
    if np.nanmax(xx) - np.nanmin(xx) < 1e-12:
        return {"index": np.array([], dtype=int), "replacements": np.array([])}
    if lambda_ is not None:
        xx = fpp.box_cox(xx, lambda_)
    if m > 1 and n > 2 * m:
        fit = _mstl_robust(xx, m)
        rem = np.asarray(fit.resid)
        detrend = xx - np.asarray(fit.trend)
        strength = 1 - np.var(rem, ddof=1) / np.var(detrend, ddof=1)
        if strength >= 0.6:
            xx = xx - np.asarray(fit.seasonal)
    _, smo = supsmu(np.arange(1, n + 1), xx)
    resid = xx - smo
    resid[miss] = np.nan
    q1, q3 = np.nanquantile(resid, [0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 3 * iqr, q3 + 3 * iqr
    outliers = np.flatnonzero((resid < lo) | (resid > hi)) if hi - lo > 1e-14 else np.array([], dtype=int)
    x2 = x.copy()
    x2.iloc[outliers] = np.nan
    x2 = na_interp(x2, lambda_=lambda_)
    if iterate > 1:
        tmp = tsoutliers(x2, iterate=1, lambda_=lambda_)
        if len(tmp["index"]):
            outliers = np.unique(np.r_[outliers, tmp["index"]]).astype(int)
            x2 = x.copy()
            x2.iloc[outliers] = np.nan
            x2 = na_interp(x2, lambda_=lambda_)
    return {"index": outliers, "replacements": x2.to_numpy()[outliers]}


def tsclean(y, lambda_: Optional[float] = None, replace_missing: bool = True):
    """forecast::tsclean: replace outliers (and missing values) with interpolated values."""
    out = tsoutliers(y, lambda_=lambda_)
    x = pd.Series(np.asarray(y, dtype=float), index=y.index, name=getattr(y, "name", None))
    x.attrs = dict(getattr(y, "attrs", {}))
    x.iloc[out["index"]] = out["replacements"]
    if replace_missing:
        x = na_interp(x, lambda_=lambda_)
    return x


# -----------------------------------------------------------------------------
# Forecasts within limits
# -----------------------------------------------------------------------------
def scaled_logit(x, a: float, b: float):
    """y = log((x - a) / (b - x)) maps (a, b) to the whole real line."""
    x = np.asarray(x, dtype=float)
    return np.log((x - a) / (b - x))


def inv_scaled_logit(y, a: float, b: float):
    """x = (b - a) * exp(y) / (1 + exp(y)) + a."""
    y = np.asarray(y, dtype=float)
    return (b - a) * np.exp(y) / (1 + np.exp(y)) + a


# -----------------------------------------------------------------------------
# Backcasting
# -----------------------------------------------------------------------------
def reverse_ts(y):
    """Reverse time: the reversed series keeps the original start/index (like reverse_ts in R)."""
    out = pd.Series(np.asarray(y, dtype=float)[::-1], index=y.index, name=getattr(y, "name", None))
    out.attrs = dict(getattr(y, "attrs", {}))
    return out


def reverse_forecast(fc: fpp.Forecast, original) -> fpp.Forecast:
    """Turn forecasts of a reversed series into backcasts placed before the original start."""
    h = len(fc.mean)
    f = fpp.frequency(original)
    t0 = fpp.ts_time(original)[0]
    times = t0 - np.arange(h, 0, -1) / f
    if isinstance(original.index, pd.PeriodIndex):
        idx = pd.period_range(end=original.index[0] - 1, periods=h, freq=original.index.freq)
    else:
        idx = pd.Index(times, name="time")
    mean = pd.Series(fc.mean.to_numpy()[::-1], index=idx)
    lo = pd.DataFrame(fc.lower.to_numpy()[::-1], index=idx, columns=fc.lower.columns)
    hi = pd.DataFrame(fc.upper.to_numpy()[::-1], index=idx, columns=fc.upper.columns)
    return fpp.Forecast("Backcasts from " + fc.method, original, mean, lo, hi,
                        pd.Series(np.nan, index=original.index), pd.Series(np.nan, index=original.index),
                        fc.level)


# -----------------------------------------------------------------------------
# h-step fitted values for a statsmodels state-space result
# -----------------------------------------------------------------------------
def hstep_fitted(res, h: int) -> np.ndarray:
    """fitted(model, h=h): forecast of y_t made at time t-h, for every t (NaN where impossible).
    Works for statsmodels SARIMAX/ARIMA results (on the model's own scale)."""
    n = res.model.nobs
    out = np.full(n, np.nan)
    for t in range(h, n):
        # information up to t-h (0-based index t-h-1), predict t
        pred = res.get_prediction(start=t - h + 1, end=t, dynamic=0).predicted_mean
        out[t] = np.asarray(pred)[-1]
    return out
