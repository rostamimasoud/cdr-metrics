"""Shared set-up of WP9 steps 3-6.

Steps 3-6 use static portfolios, every measure deployed at t = 0 (option A), as WP6: the
framework defines the reversal condition (eq. reversal) on b_{i,m}(TH) and the Pareto frontier and the
blended metric on B_m(alpha; TH) of a deployment alpha. Agricultural case of the upstream cipo model
(rpwork.models.agriculture_case: pathway, measures, unit costs, caps, power cost gamma = 1.6;
methane removal on CH4_gas), AR6M non-fossil methane. Horizons as WP5-WP8; with and without caps
(where the capped problem is not attainable, the uncapped problem is reported).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict, Optional

import numpy as np

from rpwork import metrics as Mt
from rpwork import models as M
from rpwork import solvers as S

import wp9 as W

OUT, FIG = W.OUT, W.FIG
WP6 = W.WP6_OUT
WP8 = W.HERE.parent / "WP08_multibasket_rules" / "results"
HORIZONS = W.HORIZONS
METRICS = W.METRICS
CAPS = W.CAPS
GASES = ("CH4", "N2O")
CASE = M.agriculture_case(ch4=W.CH4)
NAMES = [m.name for m in CASE.measures]
MT = 1e9
GRID_STEP = 0.1          # theta simplex and the eps grid


class Static:
    """Credits and targets of one TH (t = 0 deployment)."""

    def __init__(self, h: float):
        self.h = float(h)
        self.cm, self.pathway = CASE.model, CASE.pathway
        self.measures = {"capped": CASE.measures, "uncapped": M.without_caps(CASE.measures)}
        self.caps = {k: S.caps_of(v) for k, v in self.measures.items()}
        self.b = {m: np.array([Mt.credit(self.cm, iv, m, self.h) for iv in CASE.measures]) for m in METRICS}
        self.B = {m: float(Mt.target(self.cm, self.pathway, m, self.h)) for m in METRICS}
        sub = {s: M.species_pathway(self.pathway, [s]) for s in GASES}
        self.B_gas = {(s, m): float(Mt.target(self.cm, p, m, self.h)) for s, p in sub.items() for m in METRICS}

    def E(self, alpha) -> Dict[str, float]:
        a = np.asarray(alpha, float)
        return {m: float(a @ self.b[m]) / self.B[m] for m in METRICS}

    def cost(self, alpha) -> float:
        return float(S.total_cost(CASE.measures, np.asarray(alpha, float)))


@lru_cache(maxsize=None)
def static(h: float) -> Static:
    return Static(h)


def closed_form(measures, b, B, caps) -> Optional[np.ndarray]:
    """Least cost for one constraint b.alpha >= B, common power cost (upstream eq.
    analytic, as WP6 optima.closed_form); None if unattainable within caps."""
    if np.all(np.isfinite(caps)) and float(np.maximum(b, 0.0) @ caps) < B:
        return None
    cms = [m.cost_model for m in measures]
    gam = {c.gamma for c in cms}
    assert len(gam) == 1
    expo = 1.0 / (gam.pop() - 1.0)
    u = np.array([c.unit_cost for c in cms])
    ref = np.array([c.reference_scale for c in cms])
    bp = np.maximum(b, 0.0)

    def alpha_of(lam):
        return np.minimum(ref * np.power(lam * bp / u, expo), caps)

    lo, hi = 0.0, 1.0
    while alpha_of(hi) @ b < B:
        hi *= 2.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if alpha_of(mid) @ b < B else (lo, mid)
    return alpha_of(0.5 * (lo + hi))


def simplex(step: float = GRID_STEP):
    """theta on the 3-simplex in steps of `step`, order METRICS."""
    n = int(round(1.0 / step))
    out = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            out.append(np.array([i, j, n - i - j], float) / n)
    return out
