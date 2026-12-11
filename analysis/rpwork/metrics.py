"""Metric-generic credits and targets (Methods, metrics and targets).

For metric m in {CRF, dT, CT} and horizon TH:
  CRF : integral over [0, TH] of radiative forcing,      W m-2 yr
  dT  : temperature at TH,                               K
  CT  : integral over [0, TH] of temperature,            K yr
The credit b_{i,m} of one unit of measure i deployed at time t0 is minus the
metric applied to its response; the target B_{E,m} is the metric applied to
the emission pathway. Positive credit means cooling.

MetricPortfolio reuses every cipo.Portfolio solver (minimise_cost, the
closed-form power-cost solution, kkt_report) because those depend on the
metric only through cooling_vector() and cumulative_warming().
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from cipo import Portfolio
from cipo.expsum import Signal
from cipo.pathways import EmissionPathway
from cipo.portfolio import PortfolioResult
from cipo.profiles import Intervention, PowerCost, SpeciesRemoval

METRICS = ("CRF", "dT", "CT")
UNITS = {"CRF": "W m-2 yr", "dT": "K", "CT": "K yr"}


def _check(metric: str) -> None:
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")


def rf_signal(cm, iv: Intervention) -> Signal:
    """Forcing response of one unit of a measure deployed at t = 0, W m-2."""
    if isinstance(iv, SpeciesRemoval):
        kern = cm.rf_kernel(iv.species).scaled(-iv.efficiency)
        if iv.co2_penalty:
            kern = kern + cm.rf_kernel("CO2").scaled(iv.co2_penalty)
        return Signal.from_expsum(kern)
    return iv.flux().convolve_kernel(cm.rf_kernel("CO2"))


def temperature_signal(cm, iv: Intervention) -> Signal:
    """Temperature response of one unit deployed at t = 0, K."""
    return iv.response_signal(cm)


def pathway_rf(cm, pathway: EmissionPathway) -> Signal:
    total = Signal()
    for name, emis in pathway.emissions.items():
        total = total + emis.convolve_kernel(cm.rf_kernel(name))
    return total


def apply_metric(rf: Signal, temp: Signal, metric: str, horizon: float) -> float:
    _check(metric)
    if metric == "CRF":
        return float(rf.definite(horizon))
    if metric == "dT":
        return float(temp.eval(horizon))
    return float(temp.definite(horizon))


def credit(cm, iv: Intervention, metric: str, horizon: float, start: float = 0.0) -> float:
    """b_{i,m}(TH) for one unit deployed at time `start` (0 if start >= TH)."""
    if start >= horizon:
        return 0.0
    rf = rf_signal(cm, iv) if metric == "CRF" else Signal()
    temp = temperature_signal(cm, iv) if metric != "CRF" else Signal()
    if start:
        rf, temp = rf.shifted(start), temp.shifted(start)
    return -apply_metric(rf, temp, metric, horizon)


def target(cm, pathway: EmissionPathway, metric: str, horizon: float) -> float:
    """B_{E,m}(TH), the metric-m effect of the pathway to be compensated."""
    _check(metric)
    if metric == "CRF":
        return float(pathway_rf(cm, pathway).definite(horizon))
    if metric == "dT":
        return float(pathway.temperature(cm, horizon))
    return float(pathway.cumulative_warming(cm, horizon))


def co2_pulse_effect(cm, metric: str, horizon: float) -> float:
    """Metric-m effect of a 1 kg CO2 pulse: AGWP, AGTP or iAGTP of CO2."""
    _check(metric)
    return float({"CRF": cm.agwp, "dT": cm.agtp, "CT": cm.iagtp}[metric]("CO2", horizon))


def storage_factor(cm, iv: Intervention, metric: str, horizon: float) -> float:
    """D_{i,m}: units of measure i giving the metric-m cooling of 1 kg permanent removal."""
    b = credit(cm, iv, metric, horizon)
    return co2_pulse_effect(cm, metric, horizon) / b if b > 0 else float("nan")


class MetricPortfolio(Portfolio):
    """cipo.Portfolio whose neutrality constraint uses metric m."""

    def __init__(self, climate, interventions: Sequence[Intervention],
                 pathway: Optional[EmissionPathway] = None, horizon: float = 100.0,
                 metric: str = "CT") -> None:
        _check(metric)
        super().__init__(climate, interventions, pathway, horizon)
        self.metric = metric
        self._b: Optional[np.ndarray] = None
        self._be: Optional[float] = None

    def cooling_vector(self) -> np.ndarray:
        if self._b is None:
            self._b = np.array([credit(self.climate, iv, self.metric, self.horizon)
                                for iv in self.interventions])
        return self._b

    def cumulative_warming(self) -> float:
        """B_{E,m}(TH); the name is kept so that the inherited solvers use it."""
        if self._be is None:
            self._be = 0.0 if self.pathway is None else target(
                self.climate, self.pathway, self.metric, self.horizon)
        return self._be

    target_value = cumulative_warming

    def caps(self) -> np.ndarray:
        return np.array([np.inf if iv.max_scale is None else float(iv.max_scale)
                         for iv in self.interventions])

    def attainability(self) -> Dict[str, object]:
        """Coverage = maximum credit within capacity / target (negative credits unused)."""
        b, be, caps = self.cooling_vector(), self.cumulative_warming(), self.caps()
        pos = b > 0
        unbounded = bool(np.any(pos & ~np.isfinite(caps)))
        avail = float(np.inf) if unbounded else float(np.sum(b[pos] * caps[pos]))
        return {
            "metric": self.metric, "horizon": self.horizon, "target": be,
            "max_available": avail, "coverage": avail / be if be > 0 else float("inf"),
            "feasible": bool(unbounded or avail >= be),
            "negative_credit": [iv.name for iv, x in zip(self.interventions, b) if x <= 0],
            "unbounded": unbounded,
        }

    def compensation_ratio(self, species: str) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError("use metrics.credit / target; the upstream method is CT-only")

    def analytic_power_cost_solution(self) -> Optional[PortfolioResult]:
        """Closed form for common power costs; measures with b_i <= 0 get zero."""
        models = [iv.cost_model for iv in self.interventions]
        if not all(isinstance(m, PowerCost) for m in models):
            return None
        gammas = {m.gamma for m in models}
        if len(gammas) != 1 or next(iter(gammas)) <= 1.0:
            return None
        expo = 1.0 / (next(iter(gammas)) - 1.0)
        b, be, caps = self.cooling_vector(), self.cumulative_warming(), self.caps()
        u = np.array([m.unit_cost for m in models])
        ref = np.array([m.reference_scale for m in models])
        bp = np.maximum(b, 0.0)

        def alpha_of(lam: float) -> np.ndarray:
            return np.minimum(ref * np.power(lam * bp / u, expo), caps)

        if not self.attainability()["feasible"]:
            return None
        lo, hi = 0.0, 1.0
        while alpha_of(hi) @ b < be:
            hi *= 2.0
            if hi > 1e300:
                return None
        for _ in range(300):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if alpha_of(mid) @ b < be else (lo, mid)
        lam = 0.5 * (lo + hi)
        alpha = alpha_of(lam)
        return self._result(alpha, self.cost(alpha), True, "analytic", lam, solver="analytic")


def metric_table(cm, measures: Sequence[Intervention], pathway: EmissionPathway,
                 horizons: Sequence[float]) -> list:
    """Rows of (metric, TH, target, per-measure credit, coverage) for reporting."""
    rows = []
    for h in horizons:
        for m in METRICS:
            p = MetricPortfolio(cm, measures, pathway, h, m)
            att = p.attainability()
            row = {"metric": m, "horizon_yr": h, "unit": UNITS[m], "target": att["target"],
                   "coverage": att["coverage"], "feasible": att["feasible"],
                   "negative_credit": ",".join(att["negative_credit"])}
            row.update({f"b_{iv.name}": float(x) for iv, x in zip(measures, p.cooling_vector())})
            rows.append(row)
    return rows
