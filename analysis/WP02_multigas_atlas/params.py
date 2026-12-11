"""Uncertain parameters of the WP2 atlas and where their ranges come from.

Sampling follows the Monte Carlo method of the upstream cipo model (Methods):
every factor is drawn uniformly between its bounds on a scrambled Sobol
sequence (upstream fig4_uncertainty.SPECS / cipo ParameterSpec).

Climate (shared by all gases, ranges of upstream fig4_uncertainty.SPECS):
  thermal response magnitude x[0.70, 1.30]; CO2 permanent fraction a0 x[0.85, 1.15];
  carbon-climate feedback strength x[0.50, 1.50].
Gas (one radiative-efficiency and one lifetime factor per gas, uniform on
[1 - u, 1 + u]). Methane takes the ranges of the reference implementation,
which the baseline study describes as the assessed uncertainty. The reference implementation has no range for any other gas; those
come from the AR6 assessment that it cites, with u the AR6 5-95 % half-width
used as the bound of the uniform range, as for methane:
  CH4 family (CH4, CH4_fossil, CH4_gas share one draw; lifetime also scales tau_OH)
      RE  u = 0.14                            upstream fig4 SPECS (x[0.86, 1.14])
      tau u = 0.12                            upstream fig4 SPECS (x[0.88, 1.12])
  N2O RE  u = sqrt(0.16^2 + 0.36^2) = 0.394  AR6 Table 7.SM.9
      tau u = 10 / 109 = 0.092                AR6 7.6.1.1 (109 +- 10 yr)
  halogenated species
      RE  u = 0.22 for CFC-11 and CFC-12          AR6 Table 7.SM.12 (CFC-11), which includes
                                              the assessed 12 +- 13 % CFC adjustment
      RE  u = 0.19 (lifetime > 5 yr), 0.26 (< 5 yr)   AR6 7.3.2.4: ERF uncertainty of
                                              halogenated compounds (radiative
                                              modelling 14 % / 24 % and adjustment 13 %)
      tau u = 0.19                            not stated in AR6 text; read from Tables
                                              7.SM.10-12, where the lifetime component
                                              of GWP500 (which scales one to one with
                                              lifetime when tau << 500 yr) is 19 % for
                                              HFC-32, HFC-134a and CFC-11, so 19 % is the
                                              lifetime uncertainty AR6 itself applied.
                                              Not
                                              used: AR5 Table 8.SM.12 gives per-compound
                                              values for three gases only (CFC-11 22.6 %,
                                              CFC-12 28.8 %, HFC-134a 17.9 %), from an
                                              older assessment. Limitation: for species
                                              with lifetimes below about half a year the
                                              lifetime depends on where and when they are
                                              emitted and the real uncertainty is larger;
                                              no source gives a number, so 19 % is used.
The reference implementation gives no range for any gas other
than methane, so N2O and the halogenated species cannot follow it; AR6, which the
model reproduces, is the nearest source.
Store: durability factor on the mean storage time, uniform on [0.5, 2]
  (upstream SPECS, soil carbon and biochar durability).

Revision 2026-11-14: the first WP2 run used a log-uniform durability factor and
truncated normal gas factors; both replaced the reference implementation's
uniform sampling without a source and were reverted to the uniform ranges above.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from scipy.stats import qmc


@dataclass(frozen=True)
class Spec:
    name: str
    kind: str                 # thermal | a0 | gamma | durability | re | tau
    low: float
    high: float
    target: Optional[str] = None
    source: str = ""
    dist: str = "uniform"     # the only distribution of the reference implementation's SPECS

    def sample(self, u):
        return self.low + np.asarray(u, float) * (self.high - self.low)


CLIMATE = [
    Spec("Climate sensitivity", "thermal", 0.70, 1.30, source="upstream fig4 SPECS"),
    Spec("CO2 permanent fraction", "a0", 0.85, 1.15, source="upstream fig4 SPECS"),
    Spec("Carbon feedback strength", "gamma", 0.50, 1.50, source="upstream fig4 SPECS"),
    Spec("Storage durability", "durability", 0.50, 2.00,
         source="upstream fig4 SPECS (soil carbon and biochar durability)"),
]
N2O_RE = float(np.hypot(0.16, 0.36))


def gas_ranges(gas) -> Optional[tuple]:
    """(u_RE, u_tau, source) or None for CO2 and the methane variants other than CH4."""
    if gas.key == "CH4":
        return 0.14, 0.12, "upstream fig4 SPECS"
    if gas.key == "N2O":
        return N2O_RE, 10.0 / 109.0, "AR6 Table 7.SM.9; 7.6.1.1"
    if gas.key in ("CFC-11", "CFC-12"):
        return 0.22, 0.19, "AR6 Table 7.SM.12 (CFC-11; same adjustment for CFC-12); Tables 7.SM.10-12"
    if gas.is_halogen:
        return (0.19 if gas.lifetime > 5 else 0.26), 0.19, "AR6 7.3.2.4; Tables 7.SM.10-12"
    return None


def atlas_specs(gases) -> List[Spec]:
    specs = list(CLIMATE)
    for g in gases:
        r = gas_ranges(g)
        if r:
            specs.append(Spec(f"RE {g.key}", "re", 1 - r[0], 1 + r[0], g.key, r[2]))
            specs.append(Spec(f"lifetime {g.key}", "tau", 1 - r[1], 1 + r[1], g.key, r[2]))
    return specs


def unit_draws(specs, n: int, seed: int) -> np.ndarray:
    return qmc.Sobol(d=len(specs), scramble=True, seed=seed).random(n)


def values_from_unit(specs, u_row) -> Dict:
    out = {"thermal": 1.0, "a0": 1.0, "gamma": 1.0, "durability": 1.0, "re": {}, "tau": {}}
    for s, u in zip(specs, u_row):
        v = float(s.sample(u))
        if s.kind in ("re", "tau"):
            out[s.kind][s.target] = v
        else:
            out[s.kind] = v
    return out


def perturbed_model(model, specs, vals):
    return model.with_perturbation(thermal_scale=vals["thermal"], re_scale=vals["re"] or None,
                                   tau_scale=vals["tau"] or None, a0_scale=vals["a0"],
                                   gamma_scale=vals["gamma"])


def describe(specs) -> List[Dict]:
    """Compact record: the climate/store specs and one line per gas-range class."""
    out, seen = [], set()
    for s in specs:
        if s.kind in ("re", "tau"):
            key = (s.kind, s.low, s.high, s.source)
            if key in seen:
                continue
            seen.add(key)
            n = sum(1 for t in specs if (t.kind, t.low, t.high, t.source) == key)
            out.append(dict(kind=s.kind, dist=s.dist, low=s.low, high=s.high, n_gases=n, source=s.source))
        else:
            out.append(dict(name=s.name, kind=s.kind, dist=s.dist, low=s.low, high=s.high, source=s.source))
    return out
