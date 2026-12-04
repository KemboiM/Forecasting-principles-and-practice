"""
fpp_ch10.py -- helpers for Chapter 10 (Forecasting hierarchical or grouped time series) of
"Forecasting: Principles and Practice" (2nd ed.), Hyndman & Athanasopoulos.

The library route in Python is `hierarchicalforecast`; this module adds the *explicit matrix
algebra* of Sections 10.3-10.7 so every reconciliation method can be checked by hand and against
R's `hts` package:

    summing_matrix()          S for any hierarchy / grouping given bottom-level labels
    to_long(), aggregate_wide()  wide (one column per bottom series) <-> hierarchicalforecast long format
    reconcile_bu / _ols / _wls / _nseries / _mint      y_tilde = S P y_hat   (Eq. 10.6, 10.7)
    shrink_estim()            Schafer-Strimmer shrinkage covariance exactly as hts:::shrink.estim
    td_proportions_gsa / _gsf, td_forecast_proportions, middle_out
    P_matrix()                the mapping matrices of Section 10.6
    is_coherent()
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Structures
# ---------------------------------------------------------------------------
def summing_matrix(bottom_labels: Sequence[str], levels: Sequence[Sequence[str]]) -> pd.DataFrame:
    """Build S (n x m).

    bottom_labels : names of the m bottom series
    levels        : list of aggregation rules; each rule is a function-like list of group keys,
                    one per bottom series, e.g. ["Total"]*m, [state of each zone], ...
                    (the bottom level itself is appended automatically).
    Rows are ordered rule by rule and, within a rule, by sorted key (like hts/gts).
    """
    m = len(bottom_labels)
    rows, names = [], []
    for keys in levels:
        keys = list(keys)
        for k in sorted(set(keys)):
            rows.append([1.0 if kk == k else 0.0 for kk in keys])
            names.append(k)
    for i, b in enumerate(bottom_labels):
        r = [0.0] * m
        r[i] = 1.0
        rows.append(r)
        names.append(b)
    return pd.DataFrame(np.array(rows), index=names, columns=list(bottom_labels))


def aggregate_wide(bottom: pd.DataFrame, S: pd.DataFrame) -> pd.DataFrame:
    """All series of the structure: Y (T x n) = B (T x m) S'."""
    Y = bottom[S.columns].to_numpy() @ S.to_numpy().T
    out = pd.DataFrame(Y, index=bottom.index, columns=S.index)
    out.attrs = dict(bottom.attrs)
    return out


def to_long(wide: pd.DataFrame) -> pd.DataFrame:
    """Wide ts frame (PeriodIndex) -> long frame with unique_id, ds (Timestamp), y."""
    idx = wide.index.to_timestamp() if isinstance(wide.index, pd.PeriodIndex) else wide.index
    df = pd.DataFrame(wide.to_numpy(), index=idx, columns=list(wide.columns))  # drop attrs (arrays break pandas concat)
    df.index.name = "ds"
    long = df.reset_index().melt(id_vars="ds", var_name="unique_id", value_name="y")
    return long[["unique_id", "ds", "y"]]


def is_coherent(Y: np.ndarray, S: np.ndarray, atol: float = 1e-6) -> bool:
    """True if every row of Y (h x n) satisfies y = S b with b the bottom part."""
    Y = np.atleast_2d(Y)
    m = S.shape[1]
    return bool(np.allclose(Y, Y[:, -m:] @ S.T, atol=atol))


# ---------------------------------------------------------------------------
# Mapping matrices (Section 10.6) and reconciliation (Section 10.7)
# ---------------------------------------------------------------------------
def P_matrix(S: np.ndarray, method: str = "bu", p: Optional[np.ndarray] = None) -> np.ndarray:
    """P for bottom-up ('bu') or top-down ('td', proportions p)."""
    n, m = S.shape
    if method == "bu":
        return np.hstack([np.zeros((m, n - m)), np.eye(m)])
    if method == "td":
        P = np.zeros((m, n))
        P[:, 0] = np.asarray(p, dtype=float)
        return P
    raise ValueError(method)


def reconcile_W(yhat: np.ndarray, S: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Generalised least squares reconciliation: y_tilde = S (S' W^-1 S)^-1 S' W^-1 y_hat."""
    Winv = np.linalg.inv(W)
    P = np.linalg.solve(S.T @ Winv @ S, S.T @ Winv)
    return (S @ P @ np.atleast_2d(yhat).T).T


def reconcile_bu(yhat, S):
    return (S @ P_matrix(S, "bu") @ np.atleast_2d(yhat).T).T


def reconcile_ols(yhat, S):
    return reconcile_W(yhat, S, np.eye(S.shape[0]))


def reconcile_wls(yhat, S, resid: np.ndarray):
    """WLS with variance scaling: W = diag(mean of squared one-step residuals) (hts weights='wls')."""
    v = np.nanmean(np.asarray(resid, dtype=float) ** 2, axis=0)
    return reconcile_W(yhat, S, np.diag(v))


def reconcile_nseries(yhat, S):
    """WLS with structural scaling: W = diag(S 1) (hts weights='nseries')."""
    return reconcile_W(yhat, S, np.diag(S.sum(axis=1)))


def shrink_estim(res: np.ndarray):
    """Shrinkage covariance towards its diagonal -- a line-by-line port of hts:::shrink.estim."""
    x = np.asarray(res, dtype=float)
    n, p = x.shape
    covm = x.T @ x / n
    tar = np.diag(np.diag(covm))
    sd = np.sqrt(np.diag(covm))
    corm = covm / np.outer(sd, sd)
    xs = x / sd
    v = (1 / (n * (n - 1))) * ((xs ** 2).T @ (xs ** 2) - (1 / n) * (xs.T @ xs) ** 2)
    np.fill_diagonal(v, 0)
    corapn = np.eye(p)
    d = (corm - corapn) ** 2
    lam = float(np.clip(v.sum() / d.sum(), 0, 1))
    return lam * tar + (1 - lam) * covm, lam


def reconcile_mint(yhat, S, resid: np.ndarray, covariance: str = "shr"):
    """MinT with sample ('sam') or shrinkage ('shr') covariance of in-sample one-step residuals."""
    r = np.asarray(resid, dtype=float)
    r = r[~np.isnan(r).any(axis=1)]
    if covariance == "sam":
        W = r.T @ r / r.shape[0]
    else:
        W, _ = shrink_estim(r)
    return reconcile_W(yhat, S, W)


# ---------------------------------------------------------------------------
# Top-down and middle-out (Sections 10.4-10.5)
# ---------------------------------------------------------------------------
def td_proportions_gsa(bottom: np.ndarray, total: np.ndarray) -> np.ndarray:
    """Average historical proportions: p_j = mean_t(y_jt / y_t)  (hts 'tdgsa')."""
    return np.mean(np.asarray(bottom) / np.asarray(total)[:, None], axis=0)


def td_proportions_gsf(bottom: np.ndarray, total: np.ndarray) -> np.ndarray:
    """Proportions of the historical averages: p_j = mean(y_j) / mean(y)  (hts 'tdgsf')."""
    return np.mean(np.asarray(bottom), axis=0) / np.mean(np.asarray(total))


def reconcile_td(total_fc: np.ndarray, S: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Top-down with fixed proportions: y_tilde = S p y_hat_Total."""
    b = np.outer(np.asarray(total_fc, dtype=float), p)
    return b @ S.T


def td_forecast_proportions(yhat: np.ndarray, S: np.ndarray, parents: Dict[int, int],
                            start_node: int = 0) -> np.ndarray:
    """Top-down forecast proportions (hts 'tdfp') for a strict hierarchy.

    yhat    : h x n base forecasts in the row order of S
    parents : {child_row: parent_row} for every non-root row of S
    The forecast of `start_node` is pushed down: each child receives
    parent_coherent * (child_base / sum of its siblings' base forecasts).
    """
    yhat = np.atleast_2d(yhat)
    n = S.shape[0]
    m = S.shape[1]
    children: Dict[int, List[int]] = {}
    for c, par in parents.items():
        children.setdefault(par, []).append(c)
    out = np.zeros_like(yhat)
    out[:, start_node] = yhat[:, start_node]
    stack = [start_node]
    while stack:
        node = stack.pop()
        kids = children.get(node, [])
        if not kids:
            continue
        tot = yhat[:, kids].sum(axis=1)
        for k in kids:
            out[:, k] = out[:, node] * yhat[:, k] / tot
            stack.append(k)
    b = out[:, n - m:]
    return b @ S.T


def middle_out(yhat: np.ndarray, S: np.ndarray, parents: Dict[int, int], middle_rows: Sequence[int]) -> np.ndarray:
    """Middle-out: base forecasts at the middle level, forecast proportions below, bottom-up above."""
    yhat = np.atleast_2d(yhat)
    n, m = S.shape
    b = np.zeros((yhat.shape[0], m))
    for r in middle_rows:
        full = td_forecast_proportions(yhat, S, parents, start_node=r)
        mask = S[r] > 0
        b[:, mask] = full[:, n - m:][:, mask]
    return b @ S.T


def parents_from_S(S: np.ndarray) -> Dict[int, int]:
    """Infer the parent of each row in a strict hierarchy S (smallest strict superset row)."""
    n = S.shape[0]
    sets = [frozenset(np.flatnonzero(S[i])) for i in range(n)]
    parents = {}
    for i in range(n):
        best, size = None, None
        for j in range(n):
            if j != i and sets[i] < sets[j] and (size is None or len(sets[j]) < size):
                best, size = j, len(sets[j])
        if best is not None:
            parents[i] = best
    return parents


# ---------------------------------------------------------------------------
# Plumbing for the book's two examples (hierarchicalforecast long format)
# ---------------------------------------------------------------------------
def visnights_long(wide: pd.DataFrame) -> pd.DataFrame:
    """visnights (one column per zone) -> long frame with Country / State / Zone columns."""
    long = to_long(wide)
    long["Country"] = "Total"
    long["State"] = long["unique_id"].str[:3]
    long["Zone"] = long["unique_id"]
    return long.drop(columns="unique_id")


def prison_long(wide: pd.DataFrame) -> pd.DataFrame:
    """prison (columns like 'NSWFSentenced') -> long frame with Total / State / Gender / Legal."""
    long = to_long(wide)
    u = long["unique_id"]
    long["Total"] = "Total"
    long["State"] = u.str[:3].str.strip()
    long["Gender"] = u.str[3]
    long["Legal"] = u.str[4:].str.strip()
    return long.drop(columns="unique_id")


VISNIGHTS_SPEC = [["Country"], ["Country", "State"], ["Country", "State", "Zone"]]
PRISON_SPEC = [["Total"], ["Total", "State"], ["Total", "Gender"], ["Total", "Legal"],
               ["Total", "State", "Gender"], ["Total", "State", "Legal"], ["Total", "Gender", "Legal"],
               ["Total", "State", "Gender", "Legal"]]


def to_wide(long: pd.DataFrame, col: str = "y", ids: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Long (unique_id, ds, col) -> wide (ds x unique_id) in the order `ids`."""
    w = long.pivot(index="ds", columns="unique_id", values=col)
    return w[list(ids)] if ids is not None else w


def base_forecasts(Y_df: pd.DataFrame, model, h: int, freq: str = "QS"):
    """Fit `model` (a statsforecast model) to every series; return (Y_hat_df, Y_fitted_df)."""
    from statsforecast import StatsForecast
    sf = StatsForecast(models=[model], freq=freq, n_jobs=1)
    Y_hat = sf.forecast(df=Y_df, h=h, fitted=True)
    Y_fit = sf.forecast_fitted_values()
    return Y_hat, Y_fit


def group_accuracy(fc: pd.DataFrame, test: pd.DataFrame, train: pd.DataFrame,
                   groups: Dict[str, Sequence[str]], m: int = 4) -> pd.DataFrame:
    """Average RMSE, MAPE and MASE over the series in each group (like summarising accuracy.gts)."""
    rows = {}
    for g, cols in groups.items():
        cols = list(cols)
        e = test[cols].to_numpy() - fc[cols].to_numpy()
        rmse = np.sqrt(np.mean(e ** 2, axis=0))
        mape = np.mean(np.abs(100 * e / test[cols].to_numpy()), axis=0)
        tr = train[cols].to_numpy()
        scale = np.mean(np.abs(tr[m:] - tr[:-m]), axis=0)
        mase = np.mean(np.abs(e), axis=0) / scale
        rows[g] = {"RMSE": rmse.mean(), "MAPE": mape.mean(), "MASE": mase.mean()}
    return pd.DataFrame(rows).T
