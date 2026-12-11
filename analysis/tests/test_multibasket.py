"""Reduction under a common metric (Supplementary Note 1), with rpwork.solvers.multi_basket.

Agricultural case, CT at 100 yr, caps: one basket per gas under the same metric must have the cost
and the totals of the aggregate problem (cipo closed form via MetricPortfolio), and equal basket
shadow prices. Methane removal is admissible in the CH4 basket only. Reference numbers
(five CO2-based measures): USD 1.672 tn.
"""
import numpy as np
import pytest

from rpwork import metrics as Mt
from rpwork import models as M
from rpwork import solvers as S


def _case(drop=()):
    case = M.agriculture_case()
    ms = [m for m in case.measures if m.name not in drop]
    b = np.array([Mt.credit(case.model, iv, "CT", 100.0) for iv in ms])
    B = [Mt.target(case.model, M.species_pathway(case.pathway, [g]), "CT", 100.0) for g in ("CH4", "N2O")]
    agg = Mt.MetricPortfolio(case.model, ms, case.pathway, 100.0, "CT").analytic_power_cost_solution()
    adm = np.array([[True, m.name != "methane_removal"] for m in ms])
    return ms, b, B, agg, adm


@pytest.mark.parametrize("drop", [(), ("methane_removal",)])
def test_common_metric_reduces_to_aggregate(drop):
    ms, b, B, agg, adm = _case(drop)
    sol = S.multi_basket(ms, np.column_stack([b, b]), B, admissible=adm)
    assert sol.success
    assert sol.cost == pytest.approx(agg.cost, rel=1e-8)
    pos = agg.alpha > 0
    assert np.allclose(sol.alpha[pos], agg.alpha[pos], rtol=1e-4)
    lam = sol.extra["shadow_prices"]
    assert lam[0] == pytest.approx(lam[1], rel=1e-3)


def test_rp_text_numbers():
    ms, b, B, agg, adm = _case(("methane_removal",))
    sol = S.multi_basket(ms, np.column_stack([b, b]), B, admissible=adm)
    assert round(sol.cost / 1e12, 3) == 1.672
    assert round(agg.cost / 1e12, 3) == 1.672
