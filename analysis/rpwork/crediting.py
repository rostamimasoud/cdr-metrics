"""Current crediting practice (Methods, current-crediting rules; stage wp04).

The sector's emissions are converted with GWP100, and the temporary store is
credited with a tonne-year equivalence, in the Moura-Costa and the Lashof
variants. Both follow the original papers (checked 2026-11-16):

Moura-Costa & Wilson (2000), Sections 5 and 6.3
    Each tonne of CO2 kept out of the atmosphere for one year earns the
    equivalence factor Ef = 0.0182 t (= 1/Te, Te about 55 yr; 54.79 in the paper).
    Credit is issued year by year on the current stock, at most one per tonne:
        credit = min(1, 0.0182 * integral_0^inf A(t) dt),
    A the stock per unit peak storage. The integral covers the whole storage
    period; the paper has no 100-yr cut-off. Every cipo store family is
    normalised to unit peak stock, so the integral is its mean storage time.

Lashof (Fearnside, Lashof & Moura-Costa 2000, pp. 246-250, Fig. 5B)
    credit = [integral over the 100-yr horizon of the atmospheric CO2 without
    the project minus with it] / [100-yr integral of a 1 t CO2 pulse],
    with the decay function of the paper (SAR revised Bern approximation)
        F(t) = 0.175602 + 0.137467 e^{-t/421.093} + 0.185762 e^{-t/70.5965}
               + 0.242302 e^{-t/21.42165} + 0.258868 e^{-t/3.41537}.
    The definition is a difference of integrals, so it applies to any flux
    shape: the atmospheric excess of a measure is its flux convolved with F.
    Checks against the paper (tests/test_crediting.py): 100-yr pulse integral
    45.76 (paper "46 Mg-year"); a 50-yr delay earns 40 % (paper 40 %); an
    emission at year 50 has 60 % of the effect of one at year 0 (paper 60 %).

GWP100 (item 15)
    AR5 (NZ inventory, AR5 WGI Table 8.7): CH4 28 for all methane, N2O 265.
    AR6 WGI Table 7.15: non-fossil CH4 27.0, fossil CH4 29.8, N2O 273.
    Direct methane removal is credited GWP100 x mass removed (item 16); AR6
    uses the gas-only value 27.9 (Table 7.SM.7), AR5 uses 28.

All credits are in kg CO2-e per unit of the measure (kg CO2 at peak storage, or
kg CH4 removed). The target is the GWP100 CO2-equivalent emission over [0, TH].
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from cipo.expsum import ExpSum, Signal
from cipo.pathways import EmissionPathway
from cipo.profiles import Intervention, SpeciesRemoval

RULES = ("moura_costa", "lashof")
GWP_SETS = ("AR5", "AR6")

#: Moura-Costa & Wilson (2000): tonne-year equivalence factor, t CO2 per t-yr
MOURA_COSTA_EF = 0.0182
#: Lashof horizon (Fearnside et al. 2000), years
LASHOF_HORIZON = 100.0
#: SAR revised Bern decay function as printed in Fearnside et al. (2000)
BERN_SAR_TERMS = ((0.175602, None), (0.137467, 421.093), (0.185762, 70.5965),
                  (0.242302, 21.42165), (0.258868, 3.41537))

#: GWP100 by role of the gas; "CH4_removal" is direct removal of atmospheric methane.
GWP100 = {
    "AR5": {"CO2": 1.0, "CH4": 28.0, "CH4_fossil": 28.0, "N2O": 265.0, "CH4_removal": 28.0},
    "AR6": {"CO2": 1.0, "CH4": 27.0, "CH4_fossil": 29.8, "N2O": 273.0, "CH4_removal": 27.9},
}
#: model species of a removed methane molecule
REMOVED_METHANE = ("CH4_gas", "CH4", "CH4_fossil")


def bern_sar() -> ExpSum:
    """F(t) of Fearnside et al. (2000), fraction of a CO2 pulse still airborne."""
    modes = [(0.0 if tau is None else 1.0 / tau, [a]) for a, tau in BERN_SAR_TERMS]
    return ExpSum(modes)


def lashof_pulse_integral(horizon: float = LASHOF_HORIZON) -> float:
    """Integral of F over [0, horizon], t-yr per t emitted."""
    return float(bern_sar().definite(horizon))


def stock_integral(iv: Intervention) -> float:
    """integral_0^inf A(t) dt per unit peak stock (= mean storage time in cipo)."""
    return float(iv.mean_storage_time)


def moura_costa(iv: Intervention, ef: float = MOURA_COSTA_EF) -> float:
    """Moura-Costa credit per unit peak storage, min(1, Ef * integral A dt)."""
    return float(min(1.0, ef * stock_integral(iv)))


def lashof(iv: Intervention, horizon: float = LASHOF_HORIZON) -> float:
    """Lashof credit per unit: avoided atmospheric CO2 integral / pulse integral."""
    flux = iv.flux()
    if flux is None:
        raise TypeError(f"{iv.name}: Lashof applies to CO2 stores only")
    excess = flux.convolve_kernel(bern_sar())          # atmospheric CO2 change, t per unit
    return float(-excess.definite(horizon) / lashof_pulse_integral(horizon))


def stock_integral_to(iv: Intervention, tau) -> np.ndarray:
    """integral_0^tau A(u) du, tonne-years per unit peak stock accrued in the first tau years."""
    return -np.asarray(iv.flux().double_definite(np.maximum(np.asarray(tau, float), 0.0)), float)


def moura_costa_issued(iv: Intervention, horizon: float, sched: Optional[Signal] = None,
                       ef: float = MOURA_COSTA_EF) -> float:
    """Moura-Costa yearly crediting (Moura-Costa & Wilson 2000, Section 6.3): credits issued by TH.

    "For each tonne of carbon stored for a year, the project receives credits for 0.0182";
    at most one per tonne. A unit deployed at time t has earned min(1, Ef int_0^{TH-t} A du)
    by TH. sched = None: deployed at t = 0; otherwise the deployment schedule s(t) on [0, TH]
    and the result is int_0^TH s(t) min(1, Ef int_0^{TH-t} A) dt.
    Only temporary stores: permanent removal earns its tonne at once (the tonne-year
    equivalence applies to the temporary store), see credit_issued.
    """
    h = float(horizon)

    def earned(tau):
        return np.minimum(1.0, ef * stock_integral_to(iv, tau))

    if sched is None:
        return float(earned(h))
    # breakpoints: schedule nodes (s is piecewise linear) and the age at which a unit reaches
    # one credit (kink of the min); Gauss-Legendre on each smooth segment
    cuts = {0.0, h} | {float(t0) for t0, _ in sched.pieces if 0.0 < t0 < h}
    if earned(h) >= 1.0 and float(ef * stock_integral_to(iv, h)) > 1.0:
        from scipy.optimize import brentq
        tau1 = brentq(lambda x: ef * float(stock_integral_to(iv, x)) - 1.0, 0.0, h, xtol=1e-12, rtol=1e-14)
        if 0.0 < h - tau1 < h:
            cuts.add(h - tau1)
    pts = sorted(cuts)
    xg, wg = np.polynomial.legendre.leggauss(24)
    total = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        t = 0.5 * (b - a) * xg + 0.5 * (a + b)
        total += 0.5 * (b - a) * float(np.sum(wg * sched.eval(t) * earned(h - t)))
    return total


def credit_issued(iv: Intervention, rule: str, gwp: str, horizon: float,
                  sched: Optional[Signal] = None) -> float:
    """Credit per unit counted against the target over [0, TH].

    moura_costa: temporary stores by yearly crediting, issued by TH (moura_costa_issued);
    lashof: the store's credit at deployment (Fearnside et al. 2000 evaluate the whole
    storage path; no yearly issuance); permanent removal: one per tonne at deployment;
    methane removal: GWP100 x mass at removal.
    """
    if isinstance(iv, SpeciesRemoval) or rule == "lashof" or not np.isfinite(iv.mean_storage_time):
        return credit(iv, rule, gwp)
    if rule != "moura_costa":
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    return moura_costa_issued(iv, horizon, sched)


def credit_vector_issued(measures: Sequence[Intervention], rule: str, gwp: str, horizon: float,
                         sched: Optional[Signal] = None) -> np.ndarray:
    return np.array([credit_issued(iv, rule, gwp, horizon, sched) for iv in measures])


def store_credit(iv: Intervention, rule: str) -> float:
    if rule == "moura_costa":
        return moura_costa(iv)
    if rule == "lashof":
        return lashof(iv)
    raise ValueError(f"rule must be one of {RULES}, got {rule!r}")


def credit(iv: Intervention, rule: str, gwp: str) -> float:
    """Credited kg CO2-e per unit of measure iv under (tonne-year rule, GWP set)."""
    if isinstance(iv, SpeciesRemoval):
        if iv.species not in REMOVED_METHANE:
            raise ValueError(f"{iv.name}: no crediting rule for removal of {iv.species}")
        if iv.co2_penalty:
            raise ValueError(f"{iv.name}: a CO2 penalty is not part of the crediting rule")
        return float(iv.efficiency * GWP100[gwp]["CH4_removal"])
    return store_credit(iv, rule)


def credit_vector(measures: Sequence[Intervention], rule: str, gwp: str) -> np.ndarray:
    return np.array([credit(iv, rule, gwp) for iv in measures])


def target(pathway: EmissionPathway, horizon: float, gwp: str) -> float:
    """GWP100 CO2-equivalent emission of the pathway over [0, TH], kg CO2-e."""
    return float(sum(GWP100[gwp][s] * float(pathway.total_emission(s, horizon))
                     for s in pathway.species()))


def target_by_gas(pathway: EmissionPathway, horizon: float, gwp: str) -> Dict[str, float]:
    return {s: GWP100[gwp][s] * float(pathway.total_emission(s, horizon)) for s in pathway.species()}


# ----------------------------------------------- co-temporal deployment (WP4 item 14b)
def co2e_rate(pathway: EmissionPathway, gwp: str) -> Signal:
    """e(t) = sum_s GWP100_s x emission rate_s(t), kg CO2-e per yr."""
    sig = Signal()
    for s, e in pathway.emissions.items():
        sig = sig + e.scaled(GWP100[gwp][s])
    return sig


def schedule(pathway: EmissionPathway, horizon: float, gwp: str) -> Signal:
    """s(t) = e(t) 1[0,TH](t) / int_0^TH e: each year's deployment share, integrating to one.

    Current practice offsets each year's GWP100 CO2-e emission in that year; spreading
    every measure's total alpha_i over s(t) makes the yearly credited amount equal to
    e(t). The window is exact: s = e - (e shifted past TH).
    """
    e = co2e_rate(pathway, gwp)
    window = _cut_after(e, horizon)
    total = float(window.definite(horizon))
    if not total > 0:
        raise ValueError("no CO2-e emission in [0, TH]")
    return window.scaled(1.0 / total)


def _cut_after(sig: Signal, T: float) -> Signal:
    """sig on [0, T), zero afterwards, exactly (pieces re-based at T and subtracted)."""
    from cipo.expsum import _rebase
    if any(t0 >= T for t0, w in sig.atoms):
        raise ValueError("atoms after T are not supported")
    pieces = list(sig.pieces)
    for t0, es in sig.pieces:
        if t0 < T:
            pieces.append((T, _rebase(es, T - t0).scaled(-1.0)))
        else:
            pieces.append((t0, es.scaled(-1.0)))
    return Signal(sig.atoms, pieces)


def scheduled_response(response: Signal, sched: Signal) -> Signal:
    """(sched * response)(t): temperature response of one unit deployed along the schedule."""
    if sched.atoms:
        raise ValueError("schedule must be atom-free")
    out = Signal()
    for t0, w in response.atoms:
        out = out + sched.scaled(w).shifted(t0)
    for t0, es in response.pieces:
        out = out + sched.convolve_kernel(es).shifted(t0)
    return out
