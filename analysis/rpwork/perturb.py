"""Joint parameter sampling for uncertainty analyses (Methods, uncertainty and guaranteed neutrality).

Extends the upstream ParameterSpec kinds with cost and capacity factors and
keeps the model class (rpwork.AR6Model) and the metric through every draw,
which the upstream helpers do not (cipo.uncertainty._apply rebuilds a plain
Portfolio, i.e. cumulative temperature only).

Kinds: thermal, a0, gamma, re (species), tau (species), storage (measure),
cost (measure or "all"), cap (measure or "all"). Measures are addressed by
name or index. A methane re/tau factor reaches CH4, CH4_gas and CH4_fossil
(see rpwork.climate), so emitted and removed methane share a draw.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.stats import norm, qmc
from cipo.profiles import LinearCost, PowerCost
from cipo.uncertainty import _rescale_storage, sobol_indices

from .metrics import credit, target

Target = Union[str, int, None]


@dataclass
class Param:
    name: str
    kind: str
    low: float
    high: float
    target: Target = None
    distribution: str = "uniform"

    def sample(self, u):
        u = np.asarray(u, dtype=float)
        if self.distribution == "uniform":
            return self.low + u * (self.high - self.low)
        if self.distribution == "lognormal":
            lo, hi = np.log(self.low), np.log(self.high)
            mu, sigma = 0.5 * (lo + hi), (hi - lo) / (2.0 * 1.959963984540054)
            return np.exp(mu + sigma * norm.ppf(np.clip(u, 1e-12, 1 - 1e-12)))
        raise ValueError(f"unknown distribution {self.distribution}")


#: The seven parameters of upstream fig4_uncertainty.SPECS, measures by name.
FIG4_PARAMS = [
    Param("Climate sensitivity", "thermal", 0.70, 1.30),
    Param("CO$_2$ permanent fraction", "a0", 0.85, 1.15),
    Param("Carbon feedback strength", "gamma", 0.50, 1.50),
    Param("CH$_4$ radiative efficiency", "re", 0.86, 1.14, "CH4"),
    Param("CH$_4$ lifetime", "tau", 0.88, 1.12, "CH4"),
    Param("Soil carbon durability", "storage", 0.50, 2.00, "soil_carbon"),
    Param("Biochar durability", "storage", 0.50, 2.00, "biochar"),
]

#: Unit-cost ranges, USD per t CO2: IPCC AR6 WGIII Chapter 12
#: (Babiker et al. 2022, references.bib Babiker2022), Table 12.6, printed pp. 1275-1276, author
#: judgement ranges (checked against the chapter PDF 2026-11-17),
#: the chapter cited by the upstream model for the central costs (scenarios.UNIT_COSTS). Soil carbon's lower
#: bound -45 is set to 0 because the cost model requires a non-decreasing cost with C(0) = 0. Wood products
#: and methane removal have no assessed range and keep their central cost; DACCS is not in the
#: agricultural portfolio. Capacities stay fixed, as in the upstream model (no assessed range).
COST_RANGES_USD_PER_T = {"soil_carbon": (0.0, 100.0), "biochar": (10.0, 345.0),
                         "afforestation": (0.0, 240.0), "beccs": (15.0, 400.0)}


def cost_params(central: Dict[str, float]) -> List[Param]:
    """Uniform draws of each unit cost within its AR6 range, as factors of the central cost
    (uniform in the factor = uniform in USD/t), the uniform treatment of ranges of the upstream uncertainty script."""
    label = {"soil_carbon": "Soil carbon cost", "biochar": "Biochar cost",
             "afforestation": "Afforestation cost", "beccs": "BECCS cost"}
    return [Param(label[k], "cost", lo / central[k], hi / central[k], k)
            for k, (lo, hi) in COST_RANGES_USD_PER_T.items()]


#: The plan default before its revision (lognormal x0.5-x1.5 on all costs and all caps) was
#: replaced by item 15 on 2026-11-14 and never used; kept out of the library on purpose.


def _index(measures, tgt) -> List[int]:
    if tgt in (None, "all"):
        return list(range(len(measures)))
    if isinstance(tgt, (int, np.integer)):
        return [int(tgt)]
    hits = [i for i, m in enumerate(measures) if m.name == tgt]
    if not hits:
        raise KeyError(f"no measure named {tgt!r}")
    return hits


def _scale_cost(m, f):
    cm = m.cost_model
    if isinstance(cm, PowerCost):
        new = PowerCost(cm.unit_cost * f, cm.gamma, cm.reference_scale)
    elif isinstance(cm, LinearCost):
        new = LinearCost(cm.unit_cost * f)
    else:
        raise TypeError(type(cm).__name__)
    return dataclasses.replace(m, cost_model=new)


def apply(model, measures: Sequence, params: Sequence[Param], values: Sequence[float]):
    """(perturbed model, perturbed measures) for one draw."""
    kw = {"thermal_scale": 1.0, "a0_scale": 1.0, "gamma_scale": 1.0}
    re_scale: Dict[str, float] = {}
    tau_scale: Dict[str, float] = {}
    ms = list(measures)
    for p, v in zip(params, values):
        v = float(v)
        if p.kind == "thermal":
            kw["thermal_scale"] *= v
        elif p.kind == "a0":
            kw["a0_scale"] *= v
        elif p.kind == "gamma":
            kw["gamma_scale"] *= v
        elif p.kind == "re":
            re_scale[str(p.target)] = re_scale.get(str(p.target), 1.0) * v
        elif p.kind == "tau":
            tau_scale[str(p.target)] = tau_scale.get(str(p.target), 1.0) * v
        elif p.kind == "storage":
            for i in _index(ms, p.target):
                ms[i] = _rescale_storage(ms[i], v)
        elif p.kind == "cost":
            for i in _index(ms, p.target):
                ms[i] = _scale_cost(ms[i], v)
        elif p.kind == "cap":
            for i in _index(ms, p.target):
                if ms[i].max_scale is not None:
                    ms[i] = dataclasses.replace(ms[i], max_scale=ms[i].max_scale * v)
        else:
            raise ValueError(f"unknown parameter kind {p.kind}")
    cm = model.with_perturbation(re_scale=re_scale or None, tau_scale=tau_scale or None, **kw)
    return cm, ms


def draw(params: Sequence[Param], n: int, seed: int = 0) -> np.ndarray:
    """n x d parameter values from a scrambled Sobol sequence."""
    u = qmc.Sobol(d=len(params), scramble=True, seed=seed).random(n)
    return np.column_stack([p.sample(u[:, j]) for j, p in enumerate(params)])


def joint_moments(model, pathway, measures, params, metrics: Sequence[str], horizon: float,
                  n: int = 256, seed: int = 31) -> Dict[str, Dict[str, np.ndarray]]:
    """Per metric: samples and moments of credits b (n x N) and target B_E (n,).

    Returns mean_b, cov_b, mean_BE, var_BE, cov_bBE (N,), plus raw samples, so
    that Var(b.alpha - B_E) = a'Cov_b a + var_BE - 2 a'cov_bBE can be formed.
    """
    vals = draw(params, n, seed)
    out = {m: {"b": np.empty((n, len(measures))), "BE": np.empty(n)} for m in metrics}
    for k, v in enumerate(vals):
        cm, ms = apply(model, measures, params, v)
        for m in metrics:
            out[m]["b"][k] = [credit(cm, iv, m, horizon) for iv in ms]
            out[m]["BE"][k] = target(cm, pathway, m, horizon)
    for m in metrics:
        b, be = out[m]["b"], out[m]["BE"]
        out[m].update(mean_b=b.mean(0), cov_b=np.cov(b, rowvar=False), mean_BE=float(be.mean()),
                      var_BE=float(be.var(ddof=1)),
                      cov_bBE=np.array([np.cov(b[:, i], be)[0, 1] for i in range(b.shape[1])]),
                      values=vals)
    return out


def residual_sd(mom: Dict[str, np.ndarray], alpha: np.ndarray) -> float:
    """Standard deviation of b.alpha - B_E under the joint draws."""
    a = np.asarray(alpha, float)
    var = a @ mom["cov_b"] @ a + mom["var_BE"] - 2.0 * a @ mom["cov_bBE"]
    return float(np.sqrt(max(var, 0.0)))


def sobol(fn: Callable[[np.ndarray], float], params: Sequence[Param], n_base: int = 128,
          seed: int = 23):
    """Saltelli first/total indices (reuses cipo.uncertainty.sobol_indices)."""
    return sobol_indices(fn, params, n_base=n_base, seed=seed)
