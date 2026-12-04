"""
fpp_ch11.py -- Python helpers for Chapter 11 (Advanced forecasting methods) of
"Forecasting: Principles and Practice" (2nd ed.) by Hyndman & Athanasopoulos.

Reproduces the R `forecast` tools used in the chapter:

    fourier()            -> forecast::fourier (incl. multiple seasonal periods, duplicate removal)
    DHR                  -> dynamic harmonic regression (Fourier terms + ARIMA errors)
    ar_order_yw()        -> AR order chosen like stats::ar() (Yule-Walker + AIC), used by nnetar
    NNAR                 -> forecast::nnetar  (NNAR(p,P,k)_m, average of 20 networks, simulated PIs)
    bld_mbb_bootstrap()  -> forecast::bld.mbb.bootstrap (Box-Cox + STL + moving block bootstrap)
    bagged_ets()         -> forecast::baggedETS
    stlf()               -> forecast::stlf (STL with s.window = 11, ETS on the seasonally adjusted series)

These are teaching re-implementations; see the chapter notes for comparisons with R.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

import fpp


# -----------------------------------------------------------------------------
# STL with R's defaults
# -----------------------------------------------------------------------------
def _nextodd(x) -> int:
    x = int(round(x))
    return x + 1 if x % 2 == 0 else x


def stl_r(x, period: int, s_window="periodic", robust: bool = False):
    """statsmodels STL configured like R's stats::stl(x, s.window, robust):
    s.degree = 0, t.window = nextodd(ceiling(1.5*period/(1-1.5/s.window))), l.window = nextodd(period),
    jumps = ceiling(window/10); robust fits use inner = 1, outer = 15 iterations (as in R)."""
    import math
    from statsmodels.tsa.seasonal import STL
    x = np.asarray(x, dtype=float)
    if s_window == "periodic":
        s_window = 10 * len(x) + 1
    s_window = _nextodd(s_window)
    tw = _nextodd(math.ceil(1.5 * period / (1 - 1.5 / s_window)))
    lw = _nextodd(period)
    stl = STL(x, period=period, seasonal=s_window, trend=tw, low_pass=lw, seasonal_deg=0, trend_deg=1,
              low_pass_deg=1, seasonal_jump=math.ceil(s_window / 10), trend_jump=math.ceil(tw / 10),
              low_pass_jump=math.ceil(lw / 10), robust=robust)
    return stl.fit(inner_iter=1, outer_iter=15) if robust else stl.fit(inner_iter=2, outer_iter=0)


# -----------------------------------------------------------------------------
# Fourier terms
# -----------------------------------------------------------------------------
def fourier(n: int, period, K, h: Optional[int] = None) -> pd.DataFrame:
    """forecast::fourier(x, K) for a series of length n (or the next h periods if h given).

    period, K : numbers or sequences (multiple seasonal periods).
    Columns are named like R: S1-169, C1-169, ...
    """
    periods = np.atleast_1d(np.asarray(period, dtype=float))
    Ks = np.atleast_1d(np.asarray(K, dtype=int))
    times = np.arange(1, n + 1) if h is None else n + np.arange(1, h + 1)
    p, labels = [], []
    for per, k in zip(periods, Ks):
        for j in range(1, k + 1):
            p.append(j / per)
            labels.append((f"S{j}-{int(round(per))}", f"C{j}-{int(round(per))}"))
    keep, seen = [], []
    for i, f in enumerate(p):                      # drop duplicated frequencies (e.g. 5/845 == 1/169)
        if any(abs(f - s) < 1e-12 for s in seen):
            continue
        seen.append(f)
        keep.append(i)
    cols = {}
    for i in keep:
        f = p[i]
        if abs(2 * f - round(2 * f)) > np.finfo(float).eps:   # sin column is zero when 2f is an integer
            cols[labels[i][0]] = np.sin(2 * np.pi * f * times)
        cols[labels[i][1]] = np.cos(2 * np.pi * f * times)
    return pd.DataFrame(cols)


# -----------------------------------------------------------------------------
# Dynamic harmonic regression (two-stage estimate of regression with ARIMA errors)
# -----------------------------------------------------------------------------
@dataclass
class DHR:
    """Regression with ARIMA errors, estimated in two stages (fast for very long series).

    Stage 1: OLS of (Box-Cox transformed) y on the regressors -> coefficients beta.
    Stage 2: ARIMA(order) fitted to the regression residuals (statsforecast).
    R's Arima(xreg=) estimates both stages jointly by maximum likelihood; for long series with
    many Fourier terms the two-stage estimates are very close and orders of magnitude faster.
    """
    order: tuple = (1, 0, 0)
    lambda_: Optional[float] = None

    def fit(self, y, X):
        from statsforecast.models import ARIMA
        self.y = fpp._as_series(y) if not isinstance(y, pd.Series) else y
        z = np.asarray(self.y, dtype=float)
        if self.lambda_ is not None:
            z = fpp.box_cox(z, self.lambda_)
        Xm = np.column_stack([np.ones(len(z)), np.asarray(X, dtype=float)])
        self.beta, *_ = np.linalg.lstsq(Xm, z, rcond=None)
        self.reg_fit = Xm @ self.beta
        u = z - self.reg_fit
        self.arima = ARIMA(order=self.order, include_mean=False).fit(u)
        fitted_u = u - np.asarray(self.arima.model_["residuals"])
        self.fitted_z = self.reg_fit + fitted_u
        self.residuals = z - self.fitted_z            # innovation residuals (transformed scale)
        self.z = z
        return self

    def forecast(self, Xnew, level=(80, 95)) -> fpp.Forecast:
        Xn = np.column_stack([np.ones(len(Xnew)), np.asarray(Xnew, dtype=float)])
        h = len(Xn)
        p = self.arima.predict(h=h, level=list(level))
        reg = Xn @ self.beta
        mean = reg + np.asarray(p["mean"], dtype=float)
        idx = fpp._future_index(self.y, h)
        lo = pd.DataFrame({lv: reg + np.asarray(p[f"lo-{lv}"], dtype=float) for lv in level}, index=idx)
        hi = pd.DataFrame({lv: reg + np.asarray(p[f"hi-{lv}"], dtype=float) for lv in level}, index=idx)
        fitted = self.fitted_z
        if self.lambda_ is not None:
            mean = fpp.inv_box_cox(mean, self.lambda_)
            lo = lo.apply(lambda c: fpp.inv_box_cox(c.to_numpy(), self.lambda_))
            hi = hi.apply(lambda c: fpp.inv_box_cox(c.to_numpy(), self.lambda_))
            fitted = fpp.inv_box_cox(fitted, self.lambda_)
        o = self.order
        return fpp.Forecast(f"Regression with ARIMA({o[0]},{o[1]},{o[2]}) errors (two-stage)",
                            self.y, pd.Series(mean, index=idx), lo, hi,
                            pd.Series(fitted, index=self.y.index),
                            pd.Series(self.residuals, index=self.y.index), tuple(level))


# -----------------------------------------------------------------------------
# AR order selection like stats::ar() (Yule-Walker, AIC)
# -----------------------------------------------------------------------------
def ar_order_yw(x, order_max: Optional[int] = None) -> int:
    """Order chosen by stats::ar(x) (method 'yule-walker', aic=TRUE, demean=TRUE)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if order_max is None:
        order_max = int(min(n - 1, np.floor(10 * np.log10(n))))
    xc = x - x.mean()
    acov = np.array([np.sum(xc[: n - k] * xc[k:]) / n for k in range(order_max + 1)])
    # Durbin-Levinson recursion
    var = [acov[0]]
    phi = np.zeros(0)
    v = acov[0]
    for k in range(1, order_max + 1):
        num = acov[k] - np.sum(phi * acov[1:k][::-1]) if k > 1 else acov[1]
        pk = num / v
        phi = np.r_[phi - pk * phi[::-1], pk] if k > 1 else np.array([pk])
        v = v * (1 - pk ** 2)
        var.append(v)
    var = np.array(var)
    aic = n * np.log(var) + 2 * np.arange(order_max + 1)
    return int(np.argmin(aic))


# -----------------------------------------------------------------------------
# Neural network autoregression (forecast::nnetar)
# -----------------------------------------------------------------------------
class NNAR:
    """NNAR(p,P,k)_m: a feed-forward network with one hidden layer of k nodes whose inputs are
    lags 1..p and seasonal lags m, 2m, ..., Pm.  As in R's nnetar(): inputs are Box-Cox
    transformed (optional) and scaled, 20 networks with random starting weights are fitted
    and their predictions averaged; forecasts are made recursively; prediction intervals come
    from simulating future sample paths with normally distributed (or bootstrapped) errors.

    Network: logistic hidden units, linear output, weight decay (L2) like nnet(decay=),
    trained with L-BFGS (scikit-learn MLPRegressor).
    """

    def __init__(self, p: Optional[int] = None, P: int = 1, size: Optional[int] = None,
                 repeats: int = 20, lambda_: Optional[float] = None, decay: float = 0.0,
                 maxit: int = 100, seed: int = 0):
        self.p, self.P, self.size = p, P, size
        self.repeats, self.lambda_, self.decay, self.maxit, self.seed = repeats, lambda_, decay, maxit, seed

    def _lags(self):
        lags = list(range(1, self.p + 1))
        if self.m > 1 and self.P > 0:
            lags += [self.m * i for i in range(1, self.P + 1)]
        return sorted(set(lags))

    def fit(self, y):
        from sklearn.neural_network import MLPRegressor
        self.y = y
        self.m = int(round(fpp.frequency(y)))
        z = np.asarray(y, dtype=float)
        if self.lambda_ is not None:
            z = fpp.box_cox(z, self.lambda_)
        self.mu, self.sd = np.nanmean(z), np.nanstd(z, ddof=1)
        zs = (z - self.mu) / self.sd
        if self.m > 1 and len(z) <= 2 * self.m:
            self.m = 1
        if self.p is None:                         # like nnetar: AR order of the seasonally adjusted data
            if self.m > 1:
                from statsmodels.tsa.seasonal import STL
                sa = zs - stl_r(zs, self.m, "periodic").seasonal
                self.p = max(ar_order_yw(sa), 1)
            else:
                self.p = max(ar_order_yw(zs), 1)
        if self.m == 1:
            self.P = 0
        if self.size is None:
            self.size = int(round((self.p + self.P + 1) / 2))
        lags = self._lags()
        self.maxlag = max(lags)
        n = len(zs)
        X = np.column_stack([zs[self.maxlag - L: n - L] for L in lags])
        t = zs[self.maxlag:]
        ok = ~np.isnan(X).any(axis=1) & ~np.isnan(t)
        self.nets = []
        for r in range(self.repeats):
            net = MLPRegressor(hidden_layer_sizes=(self.size,), activation="logistic", solver="lbfgs",
                               alpha=self.decay, max_iter=self.maxit, random_state=self.seed + r,
                               tol=1e-8)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                net.fit(X[ok], t[ok])
            self.nets.append(net)
        fit_s = np.full(n, np.nan)
        fit_s[self.maxlag:][ok] = self._predict(X[ok])
        self.zs = zs
        self.fitted_s = fit_s
        self.resid_s = zs - fit_s
        self.fitted = pd.Series(self._unscale(fit_s), index=y.index)
        self.residuals = pd.Series(np.asarray(y, dtype=float) - self.fitted.to_numpy(), index=y.index)
        self.method = (f"NNAR({self.p},{self.P},{self.size})[{self.m}]" if self.m > 1 and self.P > 0
                       else f"NNAR({self.p},{self.size})")
        return self

    def _predict(self, X):
        return np.mean([net.predict(X) for net in self.nets], axis=0)

    def _unscale(self, zs):
        z = np.asarray(zs) * self.sd + self.mu
        return fpp.inv_box_cox(z, self.lambda_) if self.lambda_ is not None else z

    def _path(self, h, noise=None):
        """Recursive forecasts. noise: None (point forecast) or array (npaths, h) of errors."""
        lags = self._lags()
        npaths = 1 if noise is None else noise.shape[0]
        hist = np.tile(np.asarray(self.zs, dtype=float), (npaths, 1))
        out = np.zeros((npaths, h))
        for i in range(h):
            X = np.column_stack([hist[:, -L] for L in lags])
            v = self._predict(X)
            if noise is not None:
                v = v + noise[:, i]
            hist = np.column_stack([hist, v])
            out[:, i] = v
        return out[0] if noise is None else out

    def simulate(self, h: int, npaths: int = 1, rng: Optional[np.random.Generator] = None,
                 bootstrap: bool = False):
        """Simulated future sample paths (npaths x h), like simulate(nnetar_fit, nsim=h)."""
        rng = rng or np.random.default_rng(self.seed)
        e = self.resid_s[~np.isnan(self.resid_s)]
        e = e - e.mean()
        noise = rng.choice(e, (npaths, h)) if bootstrap else rng.normal(0, e.std(ddof=1), (npaths, h))
        return self._unscale(self._path(h, noise))

    def forecast(self, h: int = 10, PI: bool = False, npaths: int = 1000, level=(80, 95),
                 bootstrap: bool = False, seed: int = 0) -> fpp.Forecast:
        mean = self._unscale(self._path(h))
        idx = fpp._future_index(self.y, h)
        lo = pd.DataFrame(index=idx)
        hi = pd.DataFrame(index=idx)
        if PI:
            rng = np.random.default_rng(seed)
            sims = self.simulate(h, npaths, rng, bootstrap)
            for lv in level:
                lo[lv] = np.quantile(sims, 0.5 - lv / 200, axis=0)
                hi[lv] = np.quantile(sims, 0.5 + lv / 200, axis=0)
        return fpp.Forecast(self.method, self.y, pd.Series(mean, index=idx), lo, hi,
                            self.fitted, self.residuals, tuple(level) if PI else ())


# -----------------------------------------------------------------------------
# Bootstrapping and bagging
# -----------------------------------------------------------------------------
def mbb(x, window_size: int, rng: np.random.Generator):
    """Moving block bootstrap (forecast:::MBB)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    nblocks = n // window_size + 2
    starts = rng.integers(0, n - window_size + 1, nblocks)
    bx = np.concatenate([x[s: s + window_size] for s in starts])
    start_from = rng.integers(0, window_size)
    return bx[start_from: start_from + n]


def bld_mbb_bootstrap(y, num: int, block_size: Optional[int] = None, seed: int = 0):
    """Box-Cox + STL + moving-block-bootstrap series (forecast::bld.mbb.bootstrap).

    Returns a list of `num` pandas Series; the first one is the original series.
    """
    from statsmodels.tsa.seasonal import STL
    rng = np.random.default_rng(seed)
    x = np.asarray(y, dtype=float)
    freq = int(round(fpp.frequency(y)))
    if len(x) <= 2 * freq:
        freq = 1
    if block_size is None:
        block_size = 2 * freq if freq > 1 else min(8, len(x) // 2)
    out = [y.copy()]
    if num <= 1:
        return out
    lam = fpp.box_cox_lambda(y, lower=0, upper=1) if x.min() > 1e-6 else 1.0
    xb = fpp.box_cox(x, lam)
    if freq > 1:
        dec = stl_r(xb, freq, "periodic")                                            # s.window = "periodic"
        seasonal, trend, rem = dec.seasonal, dec.trend, dec.resid
    else:
        from statsmodels.nonparametric.smoothers_lowess import lowess
        tt = np.arange(len(xb))
        trend = lowess(xb, tt, frac=6 / len(xb), it=0, return_sorted=False)
        seasonal = np.zeros(len(xb))
        rem = xb - trend
    for _ in range(1, num):
        s = pd.Series(fpp.inv_box_cox(trend + seasonal + mbb(rem, block_size, rng), lam), index=y.index)
        s.attrs = dict(y.attrs)
        out.append(s)
    return out


def ets_forecast(y, h: int, level=(80, 95)):
    """AutoETS (statsforecast) forecast as dict(mean, lo-80, ...)."""
    from statsforecast.models import AutoETS
    m = int(round(fpp.frequency(y)))
    return AutoETS(season_length=max(m, 1)).fit(np.asarray(y, dtype=float)).predict(h=h, level=list(level))


def bagged_ets(y, h: int, n: int = 100, seed: int = 0, series=None) -> fpp.Forecast:
    """forecast::baggedETS + forecast(): mean of ETS forecasts over bootstrapped series.
    Interval = range (min, max) of the bootstrapped point forecasts, as in forecast.baggedModel."""
    series = series or bld_mbb_bootstrap(y, n, seed=seed)
    fcs = np.array([ets_forecast(s, h, level=())["mean"] for s in series])
    idx = fpp._future_index(y, h)
    lo = pd.DataFrame({100: fcs.min(axis=0)}, index=idx)
    hi = pd.DataFrame({100: fcs.max(axis=0)}, index=idx)
    nan = pd.Series(np.nan, index=y.index)
    f = fpp.Forecast("baggedModel (ETS)", y, pd.Series(fcs.mean(axis=0), index=idx), lo, hi, nan, nan, (100,))
    f.extra["forecasts"] = fcs
    return f


# -----------------------------------------------------------------------------
# STL + ETS (forecast::stlf)
# -----------------------------------------------------------------------------
def stlf(y, h: Optional[int] = None, s_window: int = 11, lambda_: Optional[float] = None,
         periods: Optional[Sequence[int]] = None, level=(80, 95), etsmodel: str = "ZZN",
         biasadj: bool = False) -> fpp.Forecast:
    """forecast::stlf: STL (or MSTL for several periods) decomposition; the seasonally adjusted
    series is forecast with a non-seasonal ETS model and the seasonal component(s) with a
    seasonal naive method (last cycle repeated)."""
    from statsforecast.models import AutoETS
    from statsmodels.tsa.seasonal import MSTL, STL
    periods = list(periods) if periods is not None else [int(round(fpp.frequency(y)))]
    h = h or 2 * max(periods)
    z = np.asarray(y, dtype=float)
    if lambda_ is not None:
        z = fpp.box_cox(z, lambda_)
    if len(periods) == 1:
        dec = stl_r(z, periods[0], s_window)
        seas = np.asarray(dec.seasonal).reshape(-1, 1)
    else:
        dec = MSTL(z, periods=periods, windows=[s_window + 4 * i for i in range(len(periods))]).fit()
        seas = np.asarray(dec.seasonal).reshape(len(z), -1)
    sa = z - seas.sum(axis=1)
    mod = AutoETS(season_length=1, model=etsmodel).fit(sa)
    p = mod.predict(h=h, level=list(level))
    sfc = np.zeros(h)
    for j, per in enumerate(periods):
        last = seas[-per:, j]
        sfc += np.array([last[i % per] for i in range(h)])
    idx = fpp._future_index(y, h)
    mean = np.asarray(p["mean"], dtype=float) + sfc
    lo = pd.DataFrame({lv: np.asarray(p[f"lo-{lv}"], dtype=float) + sfc for lv in level}, index=idx)
    hi = pd.DataFrame({lv: np.asarray(p[f"hi-{lv}"], dtype=float) + sfc for lv in level}, index=idx)
    if lambda_ is not None:
        if biasadj:
            fvar = ((hi[level[-1]].to_numpy() - mean) / stats.norm.ppf(0.5 + level[-1] / 200)) ** 2
            mean = fpp.inv_box_cox(mean, lambda_, biasadj=True, fvar=fvar)
        else:
            mean = fpp.inv_box_cox(mean, lambda_)
        lo = lo.apply(lambda c: fpp.inv_box_cox(c.to_numpy(), lambda_))
        hi = hi.apply(lambda c: fpp.inv_box_cox(c.to_numpy(), lambda_))
    nan = pd.Series(np.nan, index=y.index)
    f = fpp.Forecast(f"STL + {mod.model_['method']}", y, pd.Series(mean, index=idx), lo, hi, nan, nan, tuple(level))
    f.extra["decomposition"] = dec
    return f


def sf_to_forecast(y, p: dict, method: str, level=(80, 95), lambda_: Optional[float] = None,
                   biasadj: bool = False) -> fpp.Forecast:
    """Wrap a statsforecast predict() dict as an fpp.Forecast (optionally back-transforming)."""
    h = len(p["mean"])
    idx = fpp._future_index(y, h)
    mean = np.asarray(p["mean"], dtype=float)
    lo = pd.DataFrame({lv: np.asarray(p[f"lo-{lv}"], dtype=float) for lv in level if f"lo-{lv}" in p}, index=idx)
    hi = pd.DataFrame({lv: np.asarray(p[f"hi-{lv}"], dtype=float) for lv in level if f"hi-{lv}" in p}, index=idx)
    if lambda_ is not None:
        if biasadj and len(hi.columns):
            lv = hi.columns[-1]
            fvar = ((hi[lv].to_numpy() - mean) / stats.norm.ppf(0.5 + lv / 200)) ** 2
            mean = fpp.inv_box_cox(mean, lambda_, biasadj=True, fvar=fvar)
        else:
            mean = fpp.inv_box_cox(mean, lambda_)
        lo = lo.apply(lambda c: fpp.inv_box_cox(c.to_numpy(), lambda_))
        hi = hi.apply(lambda c: fpp.inv_box_cox(c.to_numpy(), lambda_))
    nan = pd.Series(np.nan, index=y.index)
    return fpp.Forecast(method, y, pd.Series(mean, index=idx), lo, hi, nan, nan, tuple(lo.columns))


def ets_spec(method: str, m: int) -> dict:
    """Translate an ETS label like 'ETS(M,Ad,M)' into statsmodels ETSModel keyword arguments."""
    inner = method[method.index("(") + 1: method.index(")")].split(",")
    e, t, s = (inner + ["N"])[:3]
    kw = {"error": "mul" if e == "M" else "add",
          "trend": None if t == "N" else ("mul" if t.startswith("M") else "add"),
          "damped_trend": t.endswith("d"),
          "seasonal": None if s == "N" else ("mul" if s == "M" else "add")}
    if kw["seasonal"]:
        kw["seasonal_periods"] = m
    return kw


def simulate_ets_path(y, h: int, rng: np.random.Generator):
    """Select an ETS model with AutoETS, refit it with statsmodels ETSModel and simulate
    one future sample path of length h (like simulate(ets(y), nsim = h))."""
    from statsforecast.models import AutoETS
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    m = int(round(fpp.frequency(y)))
    method = AutoETS(season_length=m).fit(np.asarray(y, dtype=float)).model_["method"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ETSModel(np.asarray(y, dtype=float), **ets_spec(method, m)).fit(disp=False)
        e = rng.normal(0, 1, h)
        sim = res.simulate(h, anchor="end", repetitions=1,
                           random_errors=(e * np.sqrt(res.scale)).reshape(h, 1))
    return np.asarray(sim).ravel()
