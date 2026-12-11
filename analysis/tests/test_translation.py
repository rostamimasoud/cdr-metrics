"""rpwork.translation: the identities of the decomposition (Methods; validation tiers 2-3)."""
import numpy as np
import pytest
from cipo.profiles import Afforestation, DelayedPulse, ExponentialRelease, PermanentRemoval, SpeciesRemoval

from rpwork import AR6M
from rpwork import translation as T

TH = np.array([20.0, 100.0, 500.0])
MEASURES = [ExponentialRelease(tau=50.0), DelayedPulse(tau=55.0), Afforestation(tau_growth=28.0, tau_disturbance=160.0),
            SpeciesRemoval(species="CH4_gas")]


@pytest.fixture(scope="module")
def cm():
    return AR6M()


@pytest.mark.parametrize("metric", T.METRICS)
def test_permanent_storage_factor_is_one(cm, metric):
    assert np.allclose(T.storage_factor(cm, PermanentRemoval(), TH, metric), 1.0, rtol=0, atol=1e-14)


@pytest.mark.parametrize("gas", ["CH4", "CH4_fossil", "N2O"])
def test_permanent_limit_is_igtp(cm, gas):
    a = T.compensation_ratio(cm, PermanentRemoval(), gas, TH)
    assert np.max(np.abs(a / cm.igtp(gas, TH) - 1)) < 1e-12


@pytest.mark.parametrize("iv", MEASURES, ids=lambda m: m.display)
def test_factorisation(cm, iv):
    for gas in ("CH4", "N2O"):
        a = T.compensation_ratio(cm, iv, gas, TH)
        prod = T.gas_factor(cm, gas, TH, "iGTP") * T.storage_factor(cm, iv, TH, "CT")
        assert np.max(np.abs(prod / a - 1)) < 1e-12


def test_translation_error_is_measure_independent(cm):
    for M in ("GWP", "GTP"):
        eps = T.translation_error(cm, "CH4", TH, M)
        for iv in MEASURES:
            got = T.conventional_ratio(cm, iv, "CH4", TH, M) / T.compensation_ratio(cm, iv, "CH4", TH) - 1
            assert np.max(np.abs(got - eps)) < 1e-12


def test_methane_errors_match_rp_table(cm):
    # translation-error table: eps^GWP -6.3/-7.7/-12.0 %, eps^GTP -39.2/-83.3/-89.7 %
    assert np.allclose(100 * T.translation_error(cm, "CH4", TH, "GWP"), [-6.3, -7.7, -12.0], atol=0.05)
    assert np.allclose(100 * T.translation_error(cm, "CH4", TH, "GTP"), [-39.2, -83.3, -89.7], atol=0.05)


@pytest.mark.parametrize("metric", T.METRICS)
def test_durable_store_tends_to_permanent(cm, metric):
    d = T.storage_factor(cm, ExponentialRelease(tau=1e7), TH, metric)
    assert np.max(np.abs(d - 1)) < 1e-4


def test_dT_undefined_after_crossover(cm):
    # a first-order store with a 10 yr mean storage time has turned to net warming by 100 yr
    assert np.isnan(T.storage_factor(cm, ExponentialRelease(tau=10.0), 100.0, "dT"))
    assert np.isfinite(T.storage_factor(cm, ExponentialRelease(tau=10.0), 100.0, "CT"))


@pytest.mark.parametrize("metric", ["GWP", "GTP", "CRF", "dT", "CT"])
def test_translate_record(cm, metric):
    r = T.translate(cm, "CH4", ExponentialRelease(tau=50.0), 100.0, metric)
    assert np.isclose(r.translated, r.gas_factor * r.storage_factor, rtol=1e-14)
    assert np.isclose(1 + r.total_error, (1 + r.gas_error) * (1 + r.storage_error), rtol=1e-12)
    if metric in ("GWP", "GTP", "CT"):
        assert abs(r.storage_error) < 1e-14
    if metric == "CT":
        assert abs(r.total_error) < 1e-12
