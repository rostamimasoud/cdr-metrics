"""Tests of rpwork.metrics, rpwork.solvers and rpwork.perturb."""
import dataclasses

import numpy as np
import pytest
from cipo import Portfolio
from cipo.profiles import ExponentialRelease, LinearCost

from rpwork import AR6M
from rpwork import perturb as pt
from rpwork import solvers as sv
from rpwork.metrics import METRICS, MetricPortfolio, credit, metric_table, target
from rpwork.models import agriculture_case, without_caps

CASE = agriculture_case()                 # non-fossil CH4, gas-only removal
CASE_GO = agriculture_case("gas_only")


def _portfolio(metric, h, case=CASE, measures=None):
    return MetricPortfolio(case.model, measures or case.measures, case.pathway, h, metric)


# ------------------------------------------------------------------ metrics
def test_ct_metric_portfolio_equals_upstream_portfolio():
    mp, up = _portfolio("CT", 100.0), Portfolio(CASE.model, CASE.measures, CASE.pathway, 100.0)
    np.testing.assert_allclose(mp.cooling_vector(), up.cooling_vector(), rtol=1e-13)
    assert mp.cumulative_warming() == pytest.approx(up.cumulative_warming(), rel=1e-13)


@pytest.mark.parametrize("case,cost", [(CASE, 1.270e12), (CASE_GO, 1.325e12)])
def test_d1b_headline_cost(case, cost):
    r = _portfolio("CT", 100.0, case).minimise_cost(neutral=True)
    assert r.success and r.cost == pytest.approx(cost, rel=5e-4)


def test_attainability_matches_wp1_correction_check():
    cov = {(m, h): _portfolio(m, h).attainability()["coverage"] for m in METRICS for h in (50.0, 100.0, 150.0)}
    assert cov[("dT", 100.0)] == pytest.approx(0.63, abs=0.005)
    assert cov[("CRF", 150.0)] == pytest.approx(0.96, abs=0.005)
    assert cov[("CT", 150.0)] == pytest.approx(1.03, abs=0.005)
    assert cov[("dT", 50.0)] == pytest.approx(1.16, abs=0.005)
    neg = _portfolio("dT", 100.0).attainability()["negative_credit"]
    assert set(neg) == {"soil_carbon", "wood_products"}


def test_delayed_credit():
    iv = ExponentialRelease(tau=25.0)
    for m in METRICS:
        assert credit(CASE.model, iv, m, 100.0, start=100.0) == 0.0
    shifted = -float(iv.response_signal(CASE.model).shifted(30.0).definite(100.0))
    assert credit(CASE.model, iv, "CT", 100.0, start=30.0) == pytest.approx(shifted, rel=1e-13)
    assert credit(CASE.model, iv, "CT", 100.0, start=30.0) == pytest.approx(
        credit(CASE.model, iv, "CT", 70.0), rel=1e-12)


def test_analytic_solution_handles_negative_credit():
    p = MetricPortfolio(CASE.model, without_caps(CASE.measures), CASE.pathway, 100.0, "dT")
    ana = p.analytic_power_cost_solution()
    b = p.cooling_vector()
    assert ana is not None and np.all(ana.alpha[b <= 0] == 0)
    assert ana.alpha @ b == pytest.approx(p.cumulative_warming(), rel=1e-9)


def test_metric_table_rows():
    rows = metric_table(CASE.model, CASE.measures, CASE.pathway, [20.0, 100.0])
    assert len(rows) == 6 and {r["metric"] for r in rows} == set(METRICS)


# ------------------------------------------------------------------ solvers
@pytest.mark.parametrize("metric,h", [("CT", 100.0), ("CRF", 100.0), ("dT", 50.0), ("CT", 20.0)])
def test_min_cost_equals_closed_form(metric, h):
    p = _portfolio(metric, h)
    sol = sv.min_cost(CASE.measures, [(p.cooling_vector(), p.cumulative_warming())], upper=p.caps())
    ana = p.analytic_power_cost_solution()
    assert sol.success and sol.cost == pytest.approx(ana.cost, rel=1e-6)
    assert sol.kkt["stationarity"] < sv.KKT_TOL


def test_infeasible_metric_raises_and_reports_coverage():
    p = _portfolio("dT", 100.0)
    b, B = p.cooling_vector(), p.cumulative_warming()
    t, _ = sv.max_coverage(b[None, :], [B], upper=p.caps())
    assert t == pytest.approx(0.63, abs=0.005)
    with pytest.raises(sv.SolverError):
        sv.min_cost(CASE.measures, [(b, B)], upper=p.caps())


def test_robust_three_metrics_at_20yr():
    rows = [(_portfolio(m, 20.0).cooling_vector(), _portfolio(m, 20.0).cumulative_warming()) for m in METRICS]
    caps = sv.caps_of(CASE.measures)
    rob = sv.min_cost(CASE.measures, rows, upper=caps)
    singles = [sv.min_cost(CASE.measures, [r], upper=caps).cost for r in rows]
    assert rob.success and rob.cost >= max(singles) * (1 - 1e-9)
    assert np.all(rob.slack >= -1e-6 * np.abs([B for _, B in rows]))


def test_augment_keeps_original_and_meets_target():
    p_ct, p_dt = _portfolio("CT", 50.0), _portfolio("dT", 50.0)
    base = sv.min_cost(CASE.measures, [(p_ct.cooling_vector(), p_ct.cumulative_warming())], upper=p_ct.caps())
    aug = sv.augment(CASE.measures, base.alpha, p_dt.cooling_vector(), p_dt.cumulative_warming())
    assert np.all(aug.alpha >= base.alpha - 1e-6 * np.maximum(base.alpha, 1.0))
    assert aug.alpha @ p_dt.cooling_vector() >= p_dt.cumulative_warming() * (1 - 1e-9)
    assert aug.cost >= base.cost


def test_multi_basket_common_metric_reduces_to_aggregate():
    """Reduction under a common metric (Supplementary Note 1)."""
    ms = [m for m in CASE.measures if m.name != "methane_removal"]
    from rpwork.models import species_pathway
    parts = [species_pathway(CASE.pathway, [g]) for g in ("CH4", "N2O")]
    b = np.array([credit(CASE.model, iv, "CT", 100.0) for iv in ms])
    targets = [target(CASE.model, pw, "CT", 100.0) for pw in parts]
    mb = sv.multi_basket(ms, np.column_stack([b, b]), targets)
    agg = sv.min_cost(ms, [(b, sum(targets))], upper=sv.caps_of(ms))
    assert mb.cost == pytest.approx(agg.cost, rel=1e-6)
    np.testing.assert_allclose(mb.alpha, agg.alpha, rtol=1e-4, atol=1e6)
    assert mb.extra["shadow_prices"][0] == pytest.approx(mb.extra["shadow_prices"][1], rel=1e-3)


def test_linear_costs_use_highs_with_multipliers():
    ms = [dataclasses.replace(m, cost_model=LinearCost(m.cost_model.unit_cost)) for m in CASE.measures]
    p = MetricPortfolio(CASE.model, ms, CASE.pathway, 100.0, "CT")
    sol = sv.min_cost(ms, [(p.cooling_vector(), p.cumulative_warming())], upper=p.caps())
    up = p.minimise_cost(neutral=True)
    assert "highs" in sol.message and sol.cost == pytest.approx(up.cost, rel=1e-9)
    assert sol.multipliers[0] > 0


def test_minimax_shortfall_frontier_is_monotone():
    rows = [(_portfolio(m, 20.0).cooling_vector(), _portfolio(m, 20.0).cumulative_warming()) for m in METRICS]
    rob = sv.min_cost(CASE.measures, rows, upper=sv.caps_of(CASE.measures))
    gaps = [sv.minimax_shortfall(CASE.measures, rows, rob.cost * f).extra["shortfall"] for f in (0.5, 0.8, 1.0)]
    assert gaps[0] > gaps[1] > -1e-9 and gaps[2] == pytest.approx(0.0, abs=1e-5)


def test_path_rows_semantics():
    base = np.array([1.0, 2.0])
    resp = np.array([[-1.0], [-1.0]])
    A, c = sv.path_rows(base, resp, upper=0.5)
    alpha = np.array([1.5])
    assert np.all(A @ alpha >= c)                 # net = [-0.5, 0.5] <= 0.5
    assert not np.all(A @ np.array([1.0]) >= c)   # net = [0, 1] violates


# ------------------------------------------------------------------ perturb
def test_cost_params_cover_ar6_ranges():
    from rpwork.models import UNIT_COSTS
    params = pt.cost_params(UNIT_COSTS)
    for p in params:
        lo, hi = pt.COST_RANGES_USD_PER_T[p.target]
        assert p.low * UNIT_COSTS[p.target] == pytest.approx(lo)
        assert p.high * UNIT_COSTS[p.target] == pytest.approx(hi)
    cm, ms = pt.apply(CASE.model, CASE.measures, params, [p.high for p in params])
    b = [m for m in ms if m.name == "beccs"][0]
    b0 = [m for m in CASE.measures if m.name == "beccs"][0]
    assert b.cost_model.unit_cost == pytest.approx(0.400)        # USD 400 per t, cost per kg
    assert b.cost_model.reference_scale == b0.cost_model.reference_scale
    assert b.max_scale == b0.max_scale                           # capacities fixed


def test_identity_draw_changes_nothing():
    from rpwork.models import UNIT_COSTS
    params = pt.FIG4_PARAMS + pt.cost_params(UNIT_COSTS)
    cm, ms = pt.apply(CASE.model, CASE.measures, params, np.ones(len(params)))
    for iv0, iv1 in zip(CASE.measures, ms):
        assert credit(cm, iv1, "CT", 100.0) == pytest.approx(credit(CASE.model, iv0, "CT", 100.0), rel=1e-12)
        assert iv1.cost(1e12) == pytest.approx(iv0.cost(1e12))


def test_methane_draw_reaches_removal_and_storage_draw_reaches_soil():
    params = [pt.Param("re", "re", 1.0, 1.0, "CH4"), pt.Param("soil", "storage", 1.0, 1.0, "soil_carbon")]
    cm, ms = pt.apply(CASE.model, CASE.measures, params, [1.2, 2.0])
    mr = [m for m in ms if m.name == "methane_removal"][0]
    assert credit(cm, mr, "CT", 100.0) > 1.15 * credit(CASE.model, mr, "CT", 100.0)
    assert ms[0].tau == pytest.approx(2.0 * CASE.measures[0].tau)


def test_joint_moments_shapes_and_covariance():
    mom = pt.joint_moments(CASE.model, CASE.pathway, CASE.measures, pt.FIG4_PARAMS, ["CT", "dT"], 100.0, n=16)
    N = len(CASE.measures)
    assert mom["CT"]["cov_b"].shape == (N, N) and mom["CT"]["cov_bBE"].shape == (N,)
    a = np.ones(N) * 1e12
    sd = pt.residual_sd(mom["CT"], a)
    direct = np.std(mom["CT"]["b"] @ a - mom["CT"]["BE"], ddof=1)
    assert sd == pytest.approx(direct, rel=1e-9)
