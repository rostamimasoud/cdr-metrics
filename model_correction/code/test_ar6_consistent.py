"""Regression tests for the AR6-consistent model. Run: python -m pytest -q test_ar6_consistent.py"""
import _env  # noqa: F401
import numpy as np
import pytest
from cipo import AR6, PermanentRemoval
from cipo.profiles import ExponentialRelease

from ar6_consistent import AR6C, AR6_TABLE
from validate_metrics import WP1_NINE, ar6_grid_feedback, metric

M = AR6C()


@pytest.mark.parametrize("key", sorted(WP1_NINE))
def test_wp1_nine_within_oct23_limits(key):
    kind, gas, h = key
    limit = 2.0 if kind == "GWP" else 5.0
    assert abs(metric(M, kind, gas, h) / AR6_TABLE[key] - 1) * 100 <= limit


@pytest.mark.parametrize("key", sorted(AR6_TABLE))
def test_official_scheme_reproduces_published_table(key):
    grid = {g: ar6_grid_feedback(M, g) for g in ("CH4", "CH4_fossil", "N2O")}
    kind, gas, h = key
    assert abs(metric(M, kind, gas, h, grid) / AR6_TABLE[key] - 1) < 0.007


def test_co2_has_no_extra_feedback():
    assert M.feedback_rf("CO2").is_zero
    assert float(M.agwp("CO2", 100.0)) == pytest.approx(8.95e-14, rel=2e-3)


def test_non_fossil_methane_net_carbon_is_sink_of_0p7kg():
    # long-time limit of the CO2 terms: (Y - 1) * M_CO2/M_CH4 kg CO2 per kg CH4
    ox = M.oxidation_rf("CH4")
    co2 = M.rf_kernel("CO2")
    h = 3000.0
    assert float(ox.definite(h) / co2.definite(h)) == pytest.approx(-0.25 * 44.01 / 16.043, rel=0.02)


def test_permanent_limit_is_igtp():
    for g in ("CH4", "N2O"):
        for h in (20.0, 100.0, 500.0):
            kappa = M.iagtp(g, h) / PermanentRemoval().cooling(M, h)
            assert float(kappa) == pytest.approx(float(M.igtp(g, h)), rel=1e-12)


def test_factorisation_exact_for_temporary_store():
    iv = ExponentialRelease(tau=50.0)
    for h in (20.0, 100.0, 500.0):
        kappa = M.iagtp("CH4", h) / iv.cooling(M, h)
        fact = M.igtp("CH4", h) * M.iagtp("CO2", h) / iv.cooling(M, h)
        assert float(kappa) == pytest.approx(float(fact), rel=1e-12)


def test_perturbation_keeps_conventions():
    p = M.with_perturbation(thermal_scale=1.1, gamma_scale=0.5)
    assert type(p) is type(M) and p.methane_yield == M.methane_yield
    assert p.feedback_rf("CO2").is_zero
    assert p.signature() != AR6().signature()
