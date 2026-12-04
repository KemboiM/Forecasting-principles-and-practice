"""
fpp_ch08.py -- Chapter 8 (ARIMA models) helpers for the Python half of the notes.

Mirrors the R functions the chapter uses that are not in python/fpp.py:

    tsdisplay()          -> forecast::ggtsdisplay (time plot + ACF + PACF)
    kpss()               -> urca::ur.kpss (type "mu", short lags) test statistic + 5% critical value
    ndiffs(), nsdiffs()  -> forecast::ndiffs / nsdiffs (statsforecast's ports of the R code)
    arima()              -> forecast::Arima  (statsforecast ARIMA, same CSS-ML estimation)
    auto_arima()         -> forecast::auto.arima (statsforecast AutoARIMA)
    as_forecast()        -> turn a fitted statsforecast model into an fpp.Forecast (for plots / accuracy)
    describe()           -> print a model like R's print(Arima)
    stl_periodic_adj()   -> seasadj(stl(x, s.window = "periodic"))
    arma_roots_plot()    -> autoplot(Arima) inverse characteristic roots

Following Hyndman & Athanasopoulos, Forecasting: Principles and Practice (2nd ed.), Chapter 8.
"""
from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd

import fpp

warnings.filterwarnings("ignore", message="possible convergence problem")


# -----------------------------------------------------------------------------
# Displays and tests
# -----------------------------------------------------------------------------
def tsdisplay(y, title: Optional[str] = None, lag_max: Optional[int] = None):
    """Time plot on top, ACF and PACF below -- like forecast::ggtsdisplay()."""
    import matplotlib.pyplot as plt
    y = pd.Series(y).dropna() if not isinstance(y, pd.Series) else y.dropna()
    fig = plt.figure(figsize=(8, 5.5))
    ax1 = fig.add_subplot(2, 1, 1)
    t = fpp.ts_time(y) if isinstance(y.index, pd.PeriodIndex) or y.index.dtype.kind == "f" else np.arange(len(y))
    ax1.plot(t, y.to_numpy(), lw=1, marker=".", ms=3)
    ax1.set_title(title or "")
    fpp.acf_plot(y, lag_max=lag_max, ax=fig.add_subplot(2, 2, 3), title="ACF")
    fpp.acf_plot(y, lag_max=lag_max, pacf=True, ax=fig.add_subplot(2, 2, 4), title="PACF")
    fig.tight_layout()
    return fig


def kpss(y, lags: Optional[int] = None) -> pd.Series:
    """KPSS level-stationarity test, matching urca::ur.kpss(y) (type='mu').

    lags=None uses urca's default "short" lag truncation trunc(4 * (n/100)^0.25).
    """
    from statsmodels.tsa.stattools import kpss as _kpss
    v = np.asarray(y, dtype=float)
    v = v[~np.isnan(v)]
    nlags = int(np.trunc(4 * (len(v) / 100) ** 0.25)) if lags is None else int(lags)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, p, used, crit = _kpss(v, regression="c", nlags=nlags)
    return pd.Series({"test-statistic": stat, "lags": used, "10pct": 0.347,
                      "5pct": 0.463, "2.5pct": 0.574, "1pct": 0.739})


def ndiffs(y, alpha: float = 0.05, max_d: int = 2) -> int:
    """Number of first differences needed -- a line-by-line port of forecast::ndiffs()
    (repeated KPSS tests with lag trunc(3*sqrt(n)/13); difference while p-value < alpha)."""
    x = np.asarray(y, dtype=float)
    x = x[~np.isnan(x)]

    def needs_diff(v):
        stat = kpss(v, lags=int(np.trunc(3 * np.sqrt(len(v)) / 13)))["test-statistic"]
        pv = np.interp(stat, [0.347, 0.463, 0.574, 0.739], [0.10, 0.05, 0.025, 0.01])
        return pv < alpha

    d = 0
    if np.ptp(x) == 0:
        return d
    dodiff = needs_diff(x)
    while dodiff and d < max_d:
        d += 1
        x = np.diff(x)
        if np.ptp(x) == 0:
            return d
        dodiff = needs_diff(x)
    return d


def nsdiffs(y, m: Optional[int] = None) -> int:
    """Number of seasonal differences needed (seasonal strength > 0.64) -- forecast::nsdiffs()."""
    from statsforecast.arima import nsdiffs as _nsd
    m = m or int(round(fpp.frequency(y)))
    v = np.asarray(y, dtype=float)
    return int(_nsd(v[~np.isnan(v)], period=m, test="seas"))


def diff(y, lag: int = 1):
    """R's diff(y, lag=) keeping the series metadata (frequency) for later plots."""
    out = (y - y.shift(lag)).iloc[lag:]
    out.attrs = dict(y.attrs)
    return out


# -----------------------------------------------------------------------------
# Fitting
# -----------------------------------------------------------------------------
def arima(y, order=(0, 0, 0), seasonal=(0, 0, 0), m: Optional[int] = None,
          include_mean: bool = True, include_drift: bool = False,
          include_constant: Optional[bool] = None, lambda_: Optional[float] = None,
          biasadj: bool = False, engine: str = "exact"):
    """forecast::Arima equivalent for a model whose orders YOU choose.

    Estimation: exact Gaussian maximum likelihood on the differenced series
    (statsmodels SARIMAX, simple_differencing=True) -- the same likelihood R's arima() maximises,
    so coefficients match R closely. The mean / drift are fitted as regression terms (R's
    parametrisation). The estimates are then handed to statsforecast's ARIMA (fixed=...) which
    produces forecasts, prediction intervals and residuals exactly as forecast::Arima does.

    Constant rules (as in R): mean only when d + D = 0 (include_mean), drift only when
    d + D = 1 and include_drift=True. include_constant=True/False overrides both.
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsforecast.models import ARIMA
    m = m or int(round(fpp.frequency(y)))
    p, d, q = order
    P, D, Q = seasonal
    if m <= 1:
        P = D = Q = 0
    nd = d + D
    if include_constant is not None:
        mean = include_constant and nd == 0
        drift = include_constant and nd == 1
    else:
        mean = include_mean and nd == 0
        drift = include_drift and nd == 1
    z = np.asarray(y, dtype=float)
    if lambda_ is not None:
        z = fpp.box_cox(z, lambda_)
    n = len(z)
    exog = None
    if mean:
        exog = np.ones(n)
    elif drift:
        exog = np.arange(1, n + 1, dtype=float)
    smod = SARIMAX(z, exog=exog, order=(p, d, q), seasonal_order=(P, D, Q, m if m > 1 else 0),
                   trend="n", simple_differencing=True, concentrate_scale=True)
    candidates = []
    if engine == "fast":
        methods = ()
    elif (P + D + Q > 0 and m >= 12) or n > 200:
        methods = ("lbfgs",)
    else:
        methods = ("lbfgs", "nm")
    for method in methods:            # two optimisers: ARMA likelihoods can be multimodal
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = smod.fit(disp=False, method=method, maxiter=1000 if method == "lbfgs" else 2000)
        except Exception:
            continue
        candidates.append(_sarimax_to_fixed(res, p, q, P, Q, m, mean, drift))

    # Third opinion: statsforecast's own CSS-ML optimiser.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            free = ARIMA(order=(p, d, q), seasonal_order=(P, D, Q), season_length=m,
                         include_mean=mean, include_drift=drift).fit(z)
        cb = {k: float(v) for k, v in free.model_["coef"].items()}
        candidates.append(cb)
    except Exception:
        pass

    tt = np.arange(1, n + 1, dtype=float)
    best = None
    for cand in candidates:
        b = cand.get("drift", 0.0)
        fx = {k: v for k, v in cand.items() if k != "drift"}
        zz = z - b * tt                           # drift handled as a deterministic trend
        mod = ARIMA(order=(p, d, q), seasonal_order=(P, D, Q), season_length=m,
                    include_mean=mean, include_drift=False, fixed=fx)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod.fit(zz)
        ll = float(mod.model_["loglik"])
        if best is None or ll > best[0] + 1e-8:
            best = (ll, mod, cand, b)
    ll, mod, fixed, b = best
    # statistics as forecast::Arima reports them
    k = len(fixed)
    nstar = n - d - D * (m if m > 1 else 0)
    resid = np.asarray(mod.model_["residuals"], dtype=float)
    sigma2 = np.nansum(resid ** 2) / (nstar - k)
    npar = k + 1
    aic = -2 * ll + 2 * npar
    md = mod.model_
    md["sigma2"] = sigma2
    md["aic"] = aic
    md["aicc"] = aic + 2 * npar * (npar + 1) / (nstar - npar - 1)
    md["bic"] = aic + npar * (np.log(nstar) - 2)
    md["coef_fixed"] = dict(md["coef"])
    mod._y = y
    mod._lambda = lambda_
    mod._biasadj = biasadj
    mod._drift = b
    mod._n = n
    mod._display_coef = fixed
    mod._name = _arima_label(p, d, q, P, D, Q, m, mean, drift)
    if lambda_ is not None:
        md["lambda"] = lambda_
    return mod


def _sarimax_to_fixed(res, p, q, P, Q, m, mean, drift) -> dict:
    """Map statsmodels SARIMAX parameter names to R / statsforecast names."""
    par = dict(zip(res.param_names, res.params))
    fx = {}
    for i in range(1, p + 1):
        fx[f"ar{i}"] = par[f"ar.L{i}"]
    for i in range(1, q + 1):
        fx[f"ma{i}"] = par[f"ma.L{i}"]
    for i in range(1, P + 1):
        fx[f"sar{i}"] = par[f"ar.S.L{i * m}"]
    for i in range(1, Q + 1):
        fx[f"sma{i}"] = par[f"ma.S.L{i * m}"]
    arma = ({f"ar.L{i}" for i in range(1, p + 1)} | {f"ma.L{i}" for i in range(1, q + 1)}
            | {f"ar.S.L{i * m}" for i in range(1, P + 1)} | {f"ma.S.L{i * m}" for i in range(1, Q + 1)}
            | {"sigma2"})
    xname = [k for k in res.param_names if k not in arma]
    if mean:
        fx["intercept"] = par[xname[0]]
    if drift:
        fx["drift"] = par[xname[0]]
    return fx


def _arima_label(p, d, q, P, D, Q, m, mean, drift) -> str:
    s = f"ARIMA({p},{d},{q})"
    if P + D + Q > 0 and m > 1:
        s += f"({P},{D},{Q})[{m}]"
    if mean:
        s += " with non-zero mean"
    elif drift:
        s += " with drift"
    elif d + D == 0:
        s += " with zero mean"
    return s


def _fit(mod, y, lambda_, biasadj, X):
    # statsforecast does not implement Box-Cox inside ARIMA, so (like R's Arima(lambda=))
    # we fit on the transformed scale and back-transform forecasts in as_forecast().
    z = np.asarray(y, dtype=float)
    if lambda_ is not None:
        z = fpp.box_cox(z, lambda_)
    mod.fit(z, X=X)
    mod._y = y
    mod._lambda = lambda_
    mod._biasadj = biasadj
    if lambda_ is not None:
        mod.model_["lambda"] = lambda_
    return mod


def auto_arima(y, m: Optional[int] = None, lambda_: Optional[float] = None, X=None, **kw):
    """forecast::auto.arima equivalent (statsforecast.models.AutoARIMA).

    R's default is approximation = (n > 150 or m > 12); statsforecast defaults to False,
    so we copy R's rule unless the caller sets it.
    """
    from statsforecast.models import AutoARIMA
    m = m or int(round(fpp.frequency(y)))
    if "approximation" not in kw:
        kw["approximation"] = (len(y) > 150) or (m > 12)
    mod = AutoARIMA(season_length=m, **kw)
    return _fit(mod, y, lambda_, kw.get("biasadj", False), X)


def model_name(mod) -> str:
    if hasattr(mod, "_name"):
        return mod._name
    from statsforecast.arima import arima_string
    return arima_string(mod.model_).strip()


def orders(mod) -> tuple:
    """(p, d, q, P, D, Q, m) of a fitted statsforecast ARIMA/AutoARIMA (R's arimaorder)."""
    a = mod.model_["arma"]  # p, q, P, Q, m, d, D
    return (a[0], a[5], a[1], a[2], a[6], a[3], a[4])


def coefs(mod) -> pd.Series:
    c = getattr(mod, "_display_coef", None) or mod.model_["coef"]
    return pd.Series({k: float(v) for k, v in c.items()})


def describe(mod, digits: int = 4):
    """Print a fitted model the way print(Arima) does in R."""
    md = mod.model_
    print(model_name(mod))
    if md.get("lambda") is not None:
        print(f"Box Cox transformation: lambda= {md['lambda']}")
    if len(coefs(mod)):
        print(coefs(mod).round(digits).to_frame("coef").T.to_string())
    print(f"sigma^2 = {md['sigma2']:.{digits}g}:  log likelihood = {md['loglik']:.2f}")
    print(f"AIC={md['aic']:.2f}   AICc={md['aicc']:.2f}   BIC={md['bic']:.2f}")


def as_forecast(mod, h: int, level=(80, 95), X=None, y=None) -> fpp.Forecast:
    """Forecast h steps from a fitted statsforecast model and wrap it as fpp.Forecast."""
    y = y if y is not None else mod._y
    p = {k: np.asarray(v, dtype=float) for k, v in mod.predict(h=h, X=X, level=list(level)).items()}
    lam = getattr(mod, "_lambda", None)
    idx = fpp._future_index(y, h)
    zt = np.asarray(y, dtype=float) if lam is None else fpp.box_cox(np.asarray(y, dtype=float), lam)
    fitted = zt - np.asarray(mod.model_["residuals"], dtype=float)
    b = getattr(mod, "_drift", 0.0)
    if b:
        n = len(zt)
        trend_f = b * np.arange(n + 1, n + h + 1)
        for k in list(p):
            p[k] = np.asarray(p[k]) + trend_f
    if lam is not None:
        from scipy import stats as _st
        se = (p[f"hi-{level[0]}"] - p["mean"]) / _st.norm.ppf(0.5 + level[0] / 200)
        p = dict(p)
        mean_t = p["mean"]
        p["mean"] = fpp.inv_box_cox(mean_t, lam, biasadj=getattr(mod, "_biasadj", False), fvar=se ** 2)
        for lv in level:
            p[f"lo-{lv}"] = fpp.inv_box_cox(p[f"lo-{lv}"], lam)
            p[f"hi-{lv}"] = fpp.inv_box_cox(p[f"hi-{lv}"], lam)
        fitted = fpp.inv_box_cox(fitted, lam)
    lo = pd.DataFrame({lv: p[f"lo-{lv}"] for lv in level}, index=idx)
    hi = pd.DataFrame({lv: p[f"hi-{lv}"] for lv in level}, index=idx)
    fitted = pd.Series(fitted, index=y.index)
    name = model_name(mod) if hasattr(mod, "model_") and "arma" in mod.model_ else type(mod).__name__
    return fpp.Forecast(name, y, pd.Series(p["mean"], index=idx, name="mean"), lo, hi,
                        fitted, y - fitted, tuple(level))


def n_params(mod) -> int:
    """Number of ARMA coefficients -- the 'Model df' R's checkresiduals() uses for the
    Ljung-Box test (the mean / drift / regression terms are not counted, as in R)."""
    return int(sum(1 for k in coefs(mod).index if not (k in ("intercept", "drift") or k.startswith("ex_"))))


def residuals(mod) -> pd.Series:
    """Innovation residuals (on the transformed scale when lambda is used, as in R)."""
    r = np.asarray(mod.model_["residuals"], dtype=float)
    y = mod._y
    s = pd.Series(r, index=y.index)
    s.attrs = dict(y.attrs)
    return s


def check(mod, lag: Optional[int] = None, plot: bool = True):
    """checkresiduals(fit) for a statsforecast ARIMA model."""
    return fpp.checkresiduals(residuals(mod), df=n_params(mod), lag=lag,
                              m=int(round(fpp.frequency(mod._y))), plot=plot,
                              title=f"Residuals from {model_name(mod)}")


# -----------------------------------------------------------------------------
# Other
# -----------------------------------------------------------------------------
def stl_periodic_adj(y) -> pd.Series:
    """seasadj(stl(y, s.window='periodic')): STL with a constant seasonal pattern.

    Uses R's stl() settings (s.window = 10n+1, s.degree = 0, R's window/jump rules) and, like R,
    replaces the seasonal component by its average for each season. Small differences (~0.03 on
    elecequip) remain because the two STL implementations differ in detail.
    """
    import math
    from statsmodels.tsa.seasonal import STL
    m = int(round(fpp.frequency(y)))
    n = len(y)
    sw = 10 * n + 1
    tw = int(math.ceil(1.5 * m / (1 - 1.5 / sw)))
    tw += (tw % 2 == 0)
    lw = m + (m % 2 == 0)
    res = STL(y.to_numpy(dtype=float), period=m, seasonal=sw, seasonal_deg=0, trend=tw,
              low_pass=lw, robust=False, seasonal_jump=math.ceil(sw / 10),
              trend_jump=math.ceil(tw / 10), low_pass_jump=math.ceil(lw / 10)).fit()
    t = fpp.ts_time(y)
    cyc = np.rint((t - np.floor(t + 1e-8)) * m).astype(int)
    seas = pd.Series(res.seasonal).groupby(cyc).transform("mean").to_numpy()
    out = pd.Series(y.to_numpy() - seas, index=y.index, name=f"{y.name}_sa")
    out.attrs = dict(y.attrs)
    return out


def arma_roots_plot(mod, ax=None):
    """Inverse AR and MA roots in the unit circle (autoplot(Arima) in R)."""
    import matplotlib.pyplot as plt
    md = mod.model_
    c = md["coef"]
    ar = [v for k, v in c.items() if k.startswith("ar")]
    ma = [v for k, v in c.items() if k.startswith("ma")]
    panels = [("AR", ar, lambda p: np.r_[1, -np.asarray(p)]), ("MA", ma, lambda p: np.r_[1, np.asarray(p)])]
    panels = [pn for pn in panels if len(pn[1])]
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
    axes = np.atleast_1d(axes)
    th = np.linspace(0, 2 * np.pi, 200)
    for a, (lab, p, poly) in zip(axes, panels):
        roots = np.roots(poly(p)[::-1])     # roots of 1 - phi1 z - ... (ascending coefs)
        inv = 1 / roots
        a.plot(np.cos(th), np.sin(th), color="grey")
        a.axhline(0, color="grey", lw=0.5)
        a.axvline(0, color="grey", lw=0.5)
        a.scatter(inv.real, inv.imag, color="C3" if lab == "AR" else "C0", zorder=3)
        a.set_aspect("equal")
        a.set_title(f"Inverse {lab} roots")
    fig.tight_layout()
    return axes


def ets_forecast(y, h: int, level=(80, 95), **kw) -> fpp.Forecast:
    """forecast(ets(y), h) via statsforecast AutoETS, wrapped as fpp.Forecast."""
    from statsforecast.models import AutoETS
    m = int(round(fpp.frequency(y)))
    mod = AutoETS(season_length=m, **kw).fit(y.to_numpy(dtype=float))
    mod._y = y
    fc = as_forecast(mod, h, level)
    fc.method = mod.model_["method"]
    fc.extra["model"] = mod
    return fc


def stlf_arima(y, h: int, s_window: int = 11, level=(80, 95)) -> fpp.Forecast:
    """forecast::stlf(y, method = "arima"): STL decomposition, non-seasonal auto ARIMA on the
    seasonally adjusted series, then add back the last year's seasonal component (seasonal naive)."""
    from statsmodels.tsa.seasonal import STL
    m = int(round(fpp.frequency(y)))
    res = STL(y.to_numpy(dtype=float), period=m, seasonal=s_window, robust=False).fit()
    sa = pd.Series(y.to_numpy() - res.seasonal, index=y.index)
    sa.attrs = dict(y.attrs)
    mod = auto_arima(sa, seasonal=False)
    fc = as_forecast(mod, h, level, y=sa)
    last = res.seasonal[-m:]
    seas = np.array([last[i % m] for i in range(h)])
    fc.mean = fc.mean + seas
    fc.lower = fc.lower.add(seas, axis=0)
    fc.upper = fc.upper.add(seas, axis=0)
    fc.x = y
    fc.fitted = fc.fitted + res.seasonal
    fc.residuals = y - fc.fitted
    fc.method = f"STL + {model_name(mod)}"
    return fc
