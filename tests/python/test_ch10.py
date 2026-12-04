"""Chapter 10 — every coherence / reconciliation method in Python, checked against R's hts."""
import json
import warnings

import numpy as np
import pandas as pd
import pytest
from hierarchicalforecast.core import HierarchicalReconciliation
from hierarchicalforecast.methods import BottomUp, MiddleOut, MinTrace, TopDown
from hierarchicalforecast.utils import aggregate

import fpp
import fpp_ch10 as c10
from conftest import REF

warnings.filterwarnings("ignore")
ref = json.loads((REF / "ch10_reference.json").read_text())
S = np.array(ref["S"])
BASE = np.array(ref["base"])
RES = np.array(ref["resid"])
vis = fpp.load("visnights")
vis_tr = fpp.window(vis, end=(2014, 4))


# ---- structures -----------------------------------------------------------
def test_small_hierarchy_and_grouped_S():
    Sh = c10.summing_matrix(list("abcde"), [["T"] * 5, ["A", "A", "A", "B", "B"]])
    assert Sh.shape == (8, 5) and Sh.to_numpy().sum() == 15
    Sg = c10.summing_matrix(["AX", "AY", "BX", "BY"], [["T"] * 4, ["A", "A", "B", "B"], ["X", "Y", "X", "Y"]])
    assert Sg.shape == (9, 4)


def test_tourism_S_matches_hts_smatrix():
    Y, S_df, tags = aggregate(c10.visnights_long(vis), c10.VISNIGHTS_SPEC)
    assert S_df["unique_id"].str.split("/").str[-1].tolist() == ref["names"]
    np.testing.assert_array_equal(S_df.drop(columns="unique_id").to_numpy(), S)
    zones = sorted(vis.columns)
    Sh = c10.summing_matrix(zones, [["Total"] * 20, [z[:3] for z in zones]])
    np.testing.assert_array_equal(Sh.to_numpy(), S)


def test_prison_grouped_structure_size_matches_gts():
    Y, S_df, tags = aggregate(c10.prison_long(fpp.load("prison")), c10.PRISON_SPEC)
    assert list(S_df.drop(columns="unique_id").shape) == ref["prison_dim"]


# ---- every method by hand, from R's base forecasts -----------------------
@pytest.mark.parametrize("name,fn", [
    ("bu", lambda: c10.reconcile_bu(BASE, S)),
    ("ols", lambda: c10.reconcile_ols(BASE, S)),
    ("wls", lambda: c10.reconcile_wls(BASE, S, RES)),
    ("nseries", lambda: c10.reconcile_nseries(BASE, S)),
    ("mint", lambda: c10.reconcile_mint(BASE, S, RES, "shr")),
    ("tdgsa", lambda: c10.reconcile_td(BASE[:, 0], S, c10.td_proportions_gsa(
        vis_tr[ref["bottom_names"]].to_numpy(), vis_tr.sum(axis=1).to_numpy()))),
    ("tdgsf", lambda: c10.reconcile_td(BASE[:, 0], S, c10.td_proportions_gsf(
        vis_tr[ref["bottom_names"]].to_numpy(), vis_tr.sum(axis=1).to_numpy()))),
    ("tdfp", lambda: c10.td_forecast_proportions(BASE, S, c10.parents_from_S(S))),
    ("mo", lambda: c10.middle_out(BASE, S, c10.parents_from_S(S), range(1, 7))),
])
def test_numpy_reconciliation_matches_hts(name, fn):
    out = fn()
    np.testing.assert_allclose(out, ref[name], rtol=1e-9, atol=1e-8)
    assert c10.is_coherent(out, S)


def test_base_forecasts_are_incoherent_and_bias_condition():
    assert not c10.is_coherent(BASE, S)
    P_bu = c10.P_matrix(S, "bu")
    assert np.allclose(S @ P_bu @ S, S)                       # unbiased
    p = c10.td_proportions_gsa(vis_tr[ref["bottom_names"]].to_numpy(), vis_tr.sum(axis=1).to_numpy())
    assert not np.allclose(S @ c10.P_matrix(S, "td", p) @ S, S)   # top-down is biased


def test_shrinkage_lambda_in_unit_interval():
    W, lam = c10.shrink_estim(RES)
    assert 0 <= lam <= 1 and np.all(np.linalg.eigvalsh(W) > 0)


# ---- hierarchicalforecast library, fed the same R base forecasts ---------
def _library_reconcile():
    Y, S_df, tags = aggregate(c10.visnights_long(vis_tr), c10.VISNIGHTS_SPEC)
    ids = S_df["unique_id"].tolist()
    fds = pd.date_range("2015-01-01", periods=8, freq="QS")
    Yhat = pd.DataFrame({"unique_id": np.repeat(ids, 8), "ds": np.tile(fds, len(ids)), "ARIMA": BASE.T.ravel()})
    yw = c10.to_wide(Y, "y", ids)
    fit = (yw - RES).reset_index().melt(id_vars="ds", var_name="unique_id", value_name="ARIMA")
    Yins = Y.merge(fit, on=["unique_id", "ds"])
    recs = [BottomUp(), TopDown(method="average_proportions"), TopDown(method="proportion_averages"),
            TopDown(method="forecast_proportions"),
            MiddleOut(middle_level="Country/State", top_down_method="forecast_proportions"),
            MinTrace(method="ols"), MinTrace(method="wls_var"), MinTrace(method="wls_struct"),
            MinTrace(method="mint_shrink")]
    out = HierarchicalReconciliation(reconcilers=recs).reconcile(Y_hat_df=Yhat, Y_df=Yins, S_df=S_df, tags=tags)
    return out, ids


LIB = ["bu", "tdgsa", "tdgsf", "tdfp", "mo", "ols", "wls", "nseries", "mint"]


def test_hierarchicalforecast_matches_hts():
    out, ids = _library_reconcile()
    cols = [c for c in out.columns if c.startswith("ARIMA/")]
    for key, col in zip(LIB, cols):
        w = c10.to_wide(out, col, ids).to_numpy()
        assert c10.is_coherent(w, S), key
        tol = 0.2 if key == "mint" else 1e-6       # different shrinkage estimator for MinT
        np.testing.assert_allclose(w, ref[key], atol=tol, err_msg=key)


# ---- full Python pipeline (statsforecast base forecasts) -----------------
def test_python_pipeline_all_methods_coherent_and_reasonable():
    from statsforecast.models import AutoARIMA
    Y, S_df, tags = aggregate(c10.visnights_long(vis), c10.VISNIGHTS_SPEC)
    ids = S_df["unique_id"].tolist()
    tr = Y[Y["ds"] < "2015-01-01"]
    te = c10.to_wide(Y[Y["ds"] >= "2015-01-01"], "y", ids)
    Yh, Yf = c10.base_forecasts(tr, AutoARIMA(season_length=4), h=8)
    recs = [BottomUp(), TopDown(method="forecast_proportions"), MinTrace(method="wls_var"), MinTrace(method="mint_shrink")]
    out = HierarchicalReconciliation(reconcilers=recs).reconcile(Y_hat_df=Yh, Y_df=Yf, S_df=S_df, tags=tags)
    Smat = S_df.drop(columns="unique_id").to_numpy()
    trw = c10.to_wide(tr, "y", ids)
    for col in [c for c in out.columns if c.startswith("AutoARIMA/")]:
        w = c10.to_wide(out, col, ids)
        assert c10.is_coherent(w.to_numpy(), Smat)
        acc = c10.group_accuracy(w, te, trw, {"All": ids})
        assert acc.loc["All", "MASE"] < 2.5       # sane forecasts
