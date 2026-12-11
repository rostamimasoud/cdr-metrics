"""rpwork.climate against the WP1 correction model, AR6 values and identities."""
import sys

import numpy as np
import pytest

from rpwork import AR6M, AR6_TABLE
from rpwork.env import CORRECTION

sys.path.insert(0, str(CORRECTION / "code"))
from ar6_consistent import AR6C  # noqa: E402  (correction-step record)

NF, GO = AR6M(), AR6M(ch4="gas_only")
H = (20.0, 100.0, 500.0)


@pytest.mark.parametrize("gas", ["CO2", "CH4", "CH4_fossil", "CH4_gas", "N2O", "HFC32", "SF6"])
def test_non_fossil_equals_wp1_correction(gas):
    old = AR6C()
    for h in H:
        for f in ("agwp", "agtp", "iagtp"):
            assert float(getattr(NF, f)(gas, h)) == pytest.approx(float(getattr(old, f)(gas, h)), rel=1e-13)


def test_gas_only_ch4_equals_ch4_gas():
    old = AR6C()
    for h in H:
        assert float(GO.iagtp("CH4", h)) == pytest.approx(float(old.iagtp("CH4_gas", h)), rel=1e-13)
        assert float(GO.iagtp("CH4_fossil", h)) == pytest.approx(float(NF.iagtp("CH4_fossil", h)), rel=1e-13)


def test_signature_separates_conventions():
    assert NF.signature() != GO.signature()


def test_methane_family_shares_perturbation():
    p = NF.with_perturbation(re_scale={"CH4": 1.1}, tau_scale={"CH4": 0.9}, thermal_scale=1.2)
    assert type(p) is type(NF) and p.ch4 == "non_fossil"
    for s in ("CH4", "CH4_gas", "CH4_fossil"):
        assert p.species[s].re_per_kg == pytest.approx(1.1 * NF.species[s].re_per_kg)
        assert p.species[s].tau == pytest.approx(0.9 * NF.species[s].tau)
    assert p.tau_oh == pytest.approx(0.9 * NF.tau_oh)
    assert p.feedback_rf("CO2").is_zero


def test_non_fossil_ch4_has_no_finite_cumulative_limit():
    assert NF.iagtp_limit("CH4") == -np.inf
    assert np.isfinite(GO.iagtp_limit("CH4")) and GO.iagtp_limit("CH4") > 0


WP1_NINE = [k for k in AR6_TABLE if k[0] in ("GWP", "GTP") and k[2] in (20, 100)
            and not (k[0] == "GTP" and k[2] == 20)]


@pytest.mark.parametrize("key", WP1_NINE)
def test_tier1_wp1_nine_closed_form(key):
    kind, gas, h = key
    val = float((NF.gwp if kind == "GWP" else NF.gtp)(gas, h))
    limit = 0.02 if kind == "GWP" else 0.05
    assert abs(val / AR6_TABLE[key] - 1) <= limit


def test_published_benchmark_gas_only():
    """Published compensation-ratio benchmark: 498 and 101 kg CO2 per kg CH4, TH=100, decay 20/100 yr."""
    from cipo.profiles import ExponentialRelease
    from cipo.threshold import compensation_ratio
    for decay, ref in ((20.0, 498.0), (100.0, 101.0)):
        got = float(compensation_ratio(GO, ExponentialRelease(tau=decay / 3.0), "CH4", 100.0))
        assert abs(got / ref - 1) <= 0.01


def test_factorisation_and_permanent_limit():
    from cipo.profiles import Afforestation, DelayedPulse, ExponentialRelease, LinearRelease, PermanentRemoval
    from cipo.threshold import compensation_ratio
    for iv in (PermanentRemoval(), ExponentialRelease(tau=25.0), DelayedPulse(tau=55.0),
               LinearRelease(release_time=120.0), Afforestation(tau_growth=28.0, tau_disturbance=160.0)):
        for gas in ("CH4", "N2O", "CH4_fossil"):
            for h in H:
                k = float(compensation_ratio(NF, iv, gas, h))
                fact = float(NF.igtp(gas, h)) * float(NF.iagtp("CO2", h)) / float(iv.cooling(NF, h))
                assert k == pytest.approx(fact, rel=1e-12)
    for gas in ("CH4", "N2O"):
        for h in H:
            assert float(compensation_ratio(NF, PermanentRemoval(), gas, h)) == pytest.approx(
                float(NF.igtp(gas, h)), rel=1e-12)
