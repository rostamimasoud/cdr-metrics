"""WP9 step 3: analytical metric-ranking reversals.

eq. 29: measure i is preferred to j under metric m when b_{i,m}(TH)/c_i > b_{j,m}(TH)/c_j, with
c_i the linearised marginal cost (the unit cost UNIT_COSTS). Under the upstream power cost
C_i = u_i a_i (alpha/a_i)^gamma / gamma with reference scale a_i = half the cap (upstream
scenarios._cost), the marginal cost at the reference scale is exactly u_i, so c_i = u_i is the
marginal cost linearised there.

Derivation (reported as results, derived here):
 (R1) b_{i,m} = Psi_m / D_{i,m} (definition of the storage factor), so b_{i,m}/b_{j,m} = D_{j,m}/D_{i,m}:
      the CO2 pulse effect Psi_m, the target B_E,m and hence the gas and its lifetime drop out of
      eq. 30 for every pair of CO2 stores.
 (R2) For a CO2 store with atmospheric flux F_i, the credit relative to permanent removal
      r_{i,m}(TH) = b_{i,m}/Psi_m = 1/D_{i,m} = -int_0^TH F_i(s) w_m(TH, s) ds,
      w_m(TH, s) = Psi_m(TH - s)/Psi_m(TH), Psi = AGWP, AGTP, iAGTP of CO2 for CRF, dT, CT.
      For F_i = -delta + f_i (release families) r = 1 - int_0^TH f_i(s) w_m(TH, s) ds: storage shape
      (f_i), mean storage time (time scale of f_i) and TH enter only through the release weighted by
      w_m. w_CRF and w_CT lie in [0, 1]; w_dT exceeds 1 where AGTP_CO2(TH - s) > AGTP_CO2(TH), so
      under dT a release a few decades before TH can make r_{i,dT} < 0 (net warming at TH).
 (R3) For species removal of gas s, b_{i,m} = metric-m effect of a pulse of s, so r_{i,m} = M_{s,m}
      with M = GWP, GTP, iGTP for CRF, dT, CT: here the gas and its lifetime enter, through the gas
      factors of the translation layer (r / iGTP_s = 1 + eps^M_s).
 (R4) Eq. 30 for i against permanent removal (r = 1 in every metric): a reversal between m1 and m2
      occurs exactly when c_i / c_perm lies strictly between r_{i,m1} and r_{i,m2}.
 (R5) Cost curvature: without binding caps the least-cost portfolio is alpha_i = a_i (lam b_i/u_i)^
      (1/(gamma-1)) (the upstream analytic solution), so x_i = alpha_i / a_i is ordered as b_i/u_i: the ranking
      of eq. 29 is the ranking of scaled deployments, and gamma does not enter eq. 30. Moving from
      m1 to m2 changes x_i/x_j by the factor [(b_{i,m2}/b_{j,m2})/(b_{i,m1}/b_{j,m1})]^(1/(gamma-1)):
      gamma sets how far a reversal moves the portfolio (all-or-nothing as gamma -> 1).

Numerical part: (a) eq. 29 rankings of the six agricultural measures for every metric and TH, and
every reversal (eq. 30) between every pair of metrics; (b) the reversal region map: r_{i,m} against
mean storage time for the four CO2-store families (first-order release, fixed term, constant-rate
release, afforestation with its time constants scaled together, so the shape is kept) and against
gas lifetime for species removal (a single-exponential gas; r / iGTP does not depend on its radiative
efficiency), at every TH.

Outputs (results/): reversal_ranking.csv, reversal_pairs.csv, reversal_map.csv, reversal_points.csv,
reversal_meta.json.
"""
from __future__ import annotations

import dataclasses
import itertools
import sys

import numpy as np
import pandas as pd
from cipo.climate import Species
from cipo.profiles import (Afforestation, DelayedPulse, ExponentialRelease, LinearRelease,
                           PermanentRemoval, SpeciesRemoval)

import static as ST
from rpwork import metrics as Mt
from rpwork import models as M

TAU_GRID = np.geomspace(1.0, 1000.0, 121)      # mean storage time / gas lifetime, yr
FAMILIES = ("exponential", "fixed_term", "constant_rate", "afforestation", "species_removal")
AFF = next(m for m in ST.CASE.measures if isinstance(m, Afforestation))


def store(family: str, tbar: float):
    """CO2 store of a family with mean storage time tbar."""
    if family == "exponential":
        return ExponentialRelease(tau=tbar)
    if family == "fixed_term":
        return DelayedPulse(tau=tbar)
    if family == "constant_rate":
        return LinearRelease(release_time=2.0 * tbar)
    if family == "afforestation":
        f = tbar / AFF.mean_storage_time
        return Afforestation(tau_growth=AFF.tau_growth * f, tau_disturbance=AFF.tau_disturbance * f)
    raise ValueError(family)


def generic_gas_model(cm, tau: float):
    """cm with one extra single-exponential gas 'X' (RE as N2O; r / iGTP is RE-free)."""
    sp = dict(cm.species)
    sp["X"] = Species("X", cm.species["N2O"].re_per_kg, float(tau), 0.0, "X", "generic")
    return cm.replace(species=sp)


def r_metric(cm, iv, m: str, h: float) -> float:
    return float(Mt.credit(cm, iv, m, h)) / float(Mt.co2_pulse_effect(cm, m, h))


def r_formula(cm, iv, m: str, h: float, n: int = 20001) -> float:
    """(R2) by quadrature, independent of Mt.credit: -int_0^h F(s) w_m(h, s) ds."""
    psi = {"CRF": cm.agwp, "dT": cm.agtp, "CT": cm.iagtp}[m]
    P = float(psi("CO2", h))
    if isinstance(iv, PermanentRemoval):
        return 1.0
    if isinstance(iv, DelayedPulse):
        return 1.0 - (float(psi("CO2", h - iv.tau)) / P if iv.tau < h else 0.0)
    s = np.linspace(0.0, h, n)
    w = np.asarray(psi("CO2", h - s), float) / P
    if isinstance(iv, ExponentialRelease):
        f = np.exp(-s / iv.tau) / iv.tau
        return 1.0 - float(np.trapezoid(f * w, s))
    if isinstance(iv, LinearRelease):
        f = np.where(s <= iv.release_time, 1.0 / iv.release_time, 0.0)
        return 1.0 - float(np.trapezoid(f * w, s))
    if isinstance(iv, Afforestation):
        F = np.asarray(iv.flux().eval(s), float)
        return -float(np.trapezoid(F * w, s))
    raise TypeError(type(iv).__name__)


def ranking_and_pairs():
    u = np.array([m.cost_model.unit_cost for m in ST.CASE.measures])
    rk, pr = [], []
    for h in ST.HORIZONS:
        P = ST.static(h)
        score = {m: P.b[m] / u for m in ST.METRICS}
        for m in ST.METRICS:
            order = np.argsort(-score[m])
            rk.append(dict(horizon_yr=h, metric=m, order=",".join(ST.NAMES[i] for i in order),
                           **{f"score_{n}": s for n, s in zip(ST.NAMES, score[m])},
                           **{f"r_{n}": b / float(Mt.co2_pulse_effect(P.cm, m, h)) for n, b in zip(ST.NAMES, P.b[m])}))
        for i, j in itertools.combinations(range(len(ST.NAMES)), 2):
            for m1, m2 in itertools.combinations(ST.METRICS, 2):
                d1 = score[m1][i] - score[m1][j]
                d2 = score[m2][i] - score[m2][j]
                rev = bool(np.sign(d1) * np.sign(d2) < 0)
                row = dict(horizon_yr=h, i=ST.NAMES[i], j=ST.NAMES[j], m1=m1, m2=m2,
                           i_preferred_m1=bool(d1 > 0), i_preferred_m2=bool(d2 > 0), reversal=rev,
                           cost_ratio=u[i] / u[j])
                bj1, bj2 = P.b[m1][j], P.b[m2][j]
                if bj1 > 0 and bj2 > 0:          # eq. 30 in ratio form
                    q1, q2 = P.b[m1][i] / bj1, P.b[m2][i] / bj2
                    row.update(credit_ratio_m1=q1, credit_ratio_m2=q2,
                               eq30=bool(min(q1, q2) < u[i] / u[j] < max(q1, q2)))
                pr.append(row)
    return pd.DataFrame(rk), pd.DataFrame(pr)


def region_map():
    cm = ST.CASE.model
    rows = []
    for h in ST.HORIZONS:
        for fam in FAMILIES:
            for t in TAU_GRID:
                if fam == "species_removal":
                    g = generic_gas_model(cm, t)
                    iv = SpeciesRemoval(species="X")
                    ig = float(g.igtp("X", h))
                    vals = {m: r_metric(g, iv, m, h) / ig for m in ST.METRICS}
                else:
                    vals = {m: r_metric(cm, store(fam, t), m, h) for m in ST.METRICS}
                rows.append(dict(horizon_yr=h, family=fam, x_yr=t, **{f"r_{m}": v for m, v in vals.items()},
                                 band_lo=min(vals.values()), band_hi=max(vals.values())))
    return pd.DataFrame(rows)


def points():
    """The agricultural measures on the map: x = mean storage time (gas lifetime for methane
    removal), y = c_i / c_BECCS (divided by iGTP_CH4 for methane removal, as the map's y)."""
    cm = ST.CASE.model
    u = {m.name: m.cost_model.unit_cost for m in ST.CASE.measures}
    fam = {"soil_carbon": "exponential", "biochar": "exponential", "wood_products": "fixed_term",
           "afforestation": "afforestation", "methane_removal": "species_removal"}
    rows = []
    for h in ST.HORIZONS:
        for iv in ST.CASE.measures:
            if iv.name == "beccs":
                continue
            y = u[iv.name] / u["beccs"]
            if iv.name == "methane_removal":
                x = float(cm.species[iv.species].tau)
                ig = float(cm.igtp(iv.species, h))
                y /= ig
                r = {m: r_metric(cm, iv, m, h) / ig for m in ST.METRICS}
            else:
                x = float(iv.mean_storage_time)
                r = {m: r_metric(cm, iv, m, h) for m in ST.METRICS}
            rev = [f"{a}/{b}" for a, b in itertools.combinations(ST.METRICS, 2)
                   if min(r[a], r[b]) < y < max(r[a], r[b])]
            rows.append(dict(horizon_yr=h, measure=iv.name, family=fam[iv.name], x_yr=x, y=y,
                             **{f"r_{m}": v for m, v in r.items()}, reversal_vs_beccs=",".join(rev)))
    return pd.DataFrame(rows)


def main() -> int:
    rk, pr = ranking_and_pairs()
    rk.to_csv(ST.OUT / "reversal_ranking.csv", index=False)
    pr.to_csv(ST.OUT / "reversal_pairs.csv", index=False)
    mp = region_map()
    mp.to_csv(ST.OUT / "reversal_map.csv", index=False)
    pt = points()
    pt.to_csv(ST.OUT / "reversal_points.csv", index=False)

    rev = pr[pr.reversal]
    eq = pr.dropna(subset=["eq30"])
    meta = dict(
        n_pairs=int(len(pr)), n_reversals=int(len(rev)),
        reversals_by_metric_pair={f"{a}/{b}": int(len(rev[(rev.m1 == a) & (rev.m2 == b)]))
                                  for a, b in itertools.combinations(ST.METRICS, 2)},
        reversals_by_th={f"{h:g}": int((rev.horizon_yr == h).sum()) for h in ST.HORIZONS},
        eq29_equals_eq30_where_defined=bool((eq.reversal == eq.eq30).all()),
        n_eq30_defined=int(len(eq)),
        reversals=[f"{r.horizon_yr:g} {r.i}/{r.j} {r.m1}/{r.m2}" for _, r in rev.iterrows()],
    )
    ST.W.write_json(ST.OUT / "reversal_meta.json", meta)
    with pd.option_context("display.width", 220, "display.max_colwidth", 90):
        print(rk[["horizon_yr", "metric", "order"]].to_string())
        print(pt[["horizon_yr", "measure", "x_yr", "y", "r_CRF", "r_dT", "r_CT", "reversal_vs_beccs"]]
              .round(3).to_string())
    print({k: v for k, v in meta.items() if k != "reversals"})
    print("reversal done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
