"""rpwork.crediting: tonne-year rules against the numbers printed in the original papers."""
import numpy as np
import pytest
from cipo.pathways import EmissionPathway, step
from cipo.profiles import (Afforestation, DelayedPulse, ExponentialRelease, LinearRelease,
                           PermanentRemoval, SpeciesRemoval, mean_storage_time_numeric)

from rpwork import crediting as K

STORES = [ExponentialRelease(tau=25.0), ExponentialRelease(tau=350.0), DelayedPulse(tau=55.0),
          LinearRelease(release_time=80.0), Afforestation(tau_growth=28.0, tau_disturbance=160.0)]


def test_lashof_pulse_integral_matches_paper():
    # Fearnside et al. (2000): "46 Mg-year" for 1 Mg CO2 over 100 yr
    assert K.lashof_pulse_integral(100.0) == pytest.approx(45.76, abs=0.005)


def test_lashof_fifty_year_delay_matches_paper():
    # 50-yr delay earns 40 %; an emission at year 50 has 60 % of the effect of year 0
    assert K.lashof(DelayedPulse(tau=50.0)) == pytest.approx(0.40, abs=0.005)
    f = K.bern_sar()
    assert float(f.definite(50.0)) / K.lashof_pulse_integral() == pytest.approx(0.60, abs=0.005)


def test_lashof_delayed_pulse_closed_form():
    # credit = 1 - int_0^{100-tau} F / int_0^100 F
    f = K.bern_sar()
    for tau in (10.0, 55.0, 99.0):
        exact = 1.0 - float(f.definite(100.0 - tau)) / K.lashof_pulse_integral()
        assert K.lashof(DelayedPulse(tau=tau)) == pytest.approx(exact, rel=1e-12)
    assert K.lashof(DelayedPulse(tau=150.0)) == pytest.approx(1.0, rel=1e-12)


def test_permanent_removal_earns_one_under_both_rules():
    for rule in K.RULES:
        assert K.store_credit(PermanentRemoval(), rule) == pytest.approx(1.0, rel=1e-12)


def test_moura_costa_factor_and_cap():
    assert K.moura_costa(ExponentialRelease(tau=25.0)) == pytest.approx(0.0182 * 25.0)
    assert K.moura_costa(DelayedPulse(tau=55.0)) == 1.0          # 0.0182 * 55 = 1.001, capped
    assert K.moura_costa(ExponentialRelease(tau=350.0)) == 1.0


@pytest.mark.parametrize("iv", STORES, ids=lambda m: m.display)
def test_stock_integral_is_unit_peak_tonne_years(iv):
    # cipo stores have unit peak stock, so integral A dt equals the mean storage time
    t = np.linspace(0.0, 20000.0, 400001)
    stock = -iv.flux().definite(t)
    assert float(np.max(stock)) == pytest.approx(1.0, rel=1e-6)
    assert K.stock_integral(iv) == pytest.approx(mean_storage_time_numeric(iv), rel=2e-3)


@pytest.mark.parametrize("iv", STORES, ids=lambda m: m.display)
def test_lashof_quadrature(iv):
    # independent check: atmospheric excess on a grid, by direct convolution
    t = np.linspace(0.0, 100.0, 40001)
    f = K.bern_sar()
    stock = -iv.flux().definite(t)                  # removed and still stored
    # excess = -(A(0) F + dA/ds * F): Dirac removal at t = 0, then the continuous part
    dA = np.gradient(stock, t)
    dA[0] = 0.0
    jump = stock[0]                                 # Dirac removal at t = 0 of size A(0)
    dt = t[1] - t[0]
    Ft = f.eval(t)
    excess = -jump * Ft - np.convolve(dA, Ft)[: t.size] * dt
    num = -np.trapezoid(excess, t) / K.lashof_pulse_integral()
    assert K.lashof(iv) == pytest.approx(num, rel=2e-3)


def test_methane_removal_credit():
    iv = SpeciesRemoval(species="CH4_gas")
    assert K.credit(iv, "lashof", "AR5") == 28.0
    assert K.credit(iv, "moura_costa", "AR6") == 27.9
    with pytest.raises(ValueError):
        K.credit(SpeciesRemoval(species="N2O"), "lashof", "AR6")


@pytest.fixture(scope="module")
def ramp_pathway():
    from cipo.pathways import piecewise_linear
    t = [0.0, 10.0, 25.0, 60.0, 200.0]
    return EmissionPathway({"CH4": piecewise_linear(t, [2e9, 1.8e9, 1.5e9, 1.4e9, 1.4e9]),
                            "CO2": piecewise_linear(t, [3e10, 2e10, 1e10, 1e10, 1e10])})


@pytest.mark.parametrize("h", [20.0, 40.0, 100.0])
def test_schedule_is_normalised_and_windowed(ramp_pathway, h):
    s = K.schedule(ramp_pathway, h, "AR5")
    assert float(s.definite(h)) == pytest.approx(1.0, rel=1e-13)
    assert float(s.definite(h + 80.0)) == pytest.approx(1.0, rel=1e-12)
    e = K.co2e_rate(ramp_pathway, "AR5")
    t = np.linspace(0.0, h, 7)[:-1]
    assert np.allclose(s.eval(t) * float(e.definite(h)), e.eval(t), rtol=1e-12)
    assert np.max(np.abs(s.eval(np.array([h + 1.0, h + 50.0])))) < 1e-15


def test_scheduled_permanent_removal_reproduces_co2e_pathway(ramp_pathway):
    # removing e(t) as permanent CO2 in each year = minus the CT of the CO2-e pathway
    from rpwork import AR6M
    cm = AR6M()
    h = 50.0
    s = K.schedule(ramp_pathway, h, "AR6")
    r = K.scheduled_response(PermanentRemoval().response_signal(cm), s)
    T = K.target(ramp_pathway, h, "AR6")
    co2e = EmissionPathway({"CO2": K.co2e_rate(ramp_pathway, "AR6")})
    assert -float(r.definite(h)) * T == pytest.approx(float(co2e.cumulative_warming(cm, h)), rel=1e-11)


def test_scheduled_response_quadrature(ramp_pathway):
    from rpwork import AR6M
    cm = AR6M()
    h = 30.0
    s = K.schedule(ramp_pathway, h, "AR5")
    rr = ExponentialRelease(tau=25.0).response_signal(cm)
    t = np.linspace(0.0, h, 6001)
    num = np.convolve(s.eval(t), rr.eval(t))[: t.size] * (t[1] - t[0])
    exact = K.scheduled_response(rr, s).eval(t)
    assert np.max(np.abs(exact[100:] - num[100:])) < 2e-3 * np.max(np.abs(exact))


@pytest.mark.parametrize("tau,h", [(30.0, 20.0), (30.0, 100.0), (80.0, 100.0), (10.0, 5.0)])
def test_moura_costa_yearly_crediting_at_t0(tau, h):
    # Moura-Costa & Wilson (2000) 6.3: 0.0182 per tonne-year, at most one per tonne
    assert K.moura_costa_issued(DelayedPulse(tau=tau), h) == pytest.approx(min(1.0, 0.0182 * min(h, tau)), rel=1e-12)


@pytest.mark.parametrize("h", [20.0, 54.0, 100.0, 150.0])
def test_moura_costa_yearly_crediting_constant_schedule(h):
    # constant deployment over [0, TH] of a store that outlives TH: closed form with the 1/Ef cap
    p = EmissionPathway({"CO2": step(1.0)})
    s = K.schedule(p, h, "AR5")
    te = 1.0 / 0.0182
    exact = 0.0182 * h / 2.0 if h <= te else (h - te) / h + 0.0182 * te ** 2 / (2.0 * h)
    assert K.moura_costa_issued(DelayedPulse(tau=1e4), h, s) == pytest.approx(exact, rel=1e-10)


def test_credit_issued_permanent_methane_lashof_unchanged(ramp_pathway):
    s = K.schedule(ramp_pathway, 30.0, "AR5")
    assert K.credit_issued(PermanentRemoval(), "moura_costa", "AR5", 30.0, s) == 1.0
    assert K.credit_issued(SpeciesRemoval(species="CH4_gas"), "moura_costa", "AR6", 30.0, s) == 27.9
    iv = ExponentialRelease(tau=25.0)
    assert K.credit_issued(iv, "lashof", "AR5", 30.0, s) == K.lashof(iv)
    assert K.credit_issued(iv, "moura_costa", "AR5", 1e5) == pytest.approx(K.moura_costa(iv), rel=1e-9)


def test_target_is_gwp100_weighted_emission():
    p = EmissionPathway({"CH4": step(2.0), "N2O": step(0.5), "CO2": step(10.0), "CH4_fossil": step(1.0)})
    th = 30.0
    assert K.target(p, th, "AR5") == pytest.approx(th * (2 * 28 + 0.5 * 265 + 10 + 28))
    assert K.target(p, th, "AR6") == pytest.approx(th * (2 * 27.0 + 0.5 * 273 + 10 + 29.8))
