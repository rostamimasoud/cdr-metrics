"""rpwork.fastint: interval-merged product integrals equal cipo's pairwise ones."""
import numpy as np
import pytest
from cipo import Portfolio
from cipo.pathways import EmissionPathway, piecewise_linear

from rpwork import AR6M
from rpwork import fastint as F
from rpwork import models as M


@pytest.fixture(scope="module")
def case():
    cm = AR6M()
    t = np.r_[np.arange(0.0, 26.0, 1.0), 35.0, 75.0, 200.0]
    rng = np.random.default_rng(3)
    ch4 = 1.0e9 * (1.2 + 0.05 * rng.standard_normal(t.size))
    n2o = 2.4e7 * (1.0 + 0.03 * rng.standard_normal(t.size))
    co2 = 2.0e10 * np.linspace(1.0, 0.4, t.size)
    p = EmissionPathway({"CH4": piecewise_linear(t, ch4), "N2O": piecewise_linear(t, n2o),
                         "CO2": piecewise_linear(t, co2)})
    return cm, p, M.net_zero_measures()


@pytest.mark.parametrize("h", [20.0, 57.5, 150.0])
def test_quadratic_matches_cipo(case, h):
    cm, p, ms = case
    port = Portfolio(cm, ms, p, h)
    Q = F.Quadratic(p.response(cm), port.responses(), h)
    assert Q.c0 == pytest.approx(port.baseline_deviation(), rel=1e-10)
    assert np.allclose(Q.q, port.overlap_vector(), rtol=1e-10, atol=0)
    assert np.allclose(Q.G, port.gram_matrix(), rtol=1e-10, atol=1e-12 * np.abs(port.gram_matrix()).max())
    alpha = np.array([m.max_scale for m in ms]) * 0.3
    assert Q(alpha) == pytest.approx(port.deviation(alpha), rel=1e-10)


def test_product_integral_matches_cipo(case):
    cm, p, ms = case
    f = p.response(cm)
    g = ms[0].response_signal(cm)
    for h in (10.0, 100.0):
        assert F.product_integral(f, g, h) == pytest.approx(f.continuous_product_integral(g, h), rel=1e-10)
