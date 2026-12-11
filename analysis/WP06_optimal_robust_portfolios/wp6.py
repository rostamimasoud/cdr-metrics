"""Shared set-up of WP6: metric-specific and metric-robust portfolios.

Agricultural case of the upstream cipo model (rpwork.models.agriculture_case: pathway, measures,
unit costs, caps and power cost gamma = 1.6 unchanged; methane removal on CH4_gas), AR6M with
non-fossil methane (main) and gas-only methane ("reported as a sensitivity case").
All measures deployed at t = 0 (option A). Horizons as WP5.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from rpwork import fastint as F
from rpwork import metrics as Mt
from rpwork import models as M

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
FIG = HERE / "figures"
HORIZONS = (20.0, 30.0, 50.0, 75.0, 100.0, 120.0, 150.0)
METRICS = Mt.METRICS                       # ("CRF", "dT", "CT")
CH4_CASES = ("non_fossil", "gas_only")
CAPS = ("capped", "uncapped")
#: alpha_R with capacity limits at 20 and 50 yr only, without
#: capacity limits at every horizon; "at longer horizons the robust analysis rests on the
#: minimax-shortfall frontier" (capped TH > 50 yr)
ROBUST_CAPPED_TH = (20.0, 50.0)
FRONTIER_CAPPED_TH = tuple(h for h in HORIZONS if h > 50.0)
N_FRONTIER = 18                            # 15-20 budget points
#: agreement of the numerical solver with the closed form (as WP4): cost exact, alpha loose
COST_RTOL, ALPHA_RTOL = 1e-9, 1e-4
SERIES_T = np.arange(0.0, 201.0, 1.0)      # annual grid for "annual net temperature change"
PEAK_GRID = 2001                           # cipo Portfolio.peak_deviation


class Problem:
    """Everything metric-specific for one (methane case, TH)."""

    def __init__(self, ch4: str, horizon: float):
        case = M.agriculture_case(ch4=ch4)
        self.ch4, self.h = ch4, float(horizon)
        self.cm, self.pathway = case.model, case.pathway
        self.measures = {"capped": case.measures, "uncapped": M.without_caps(case.measures)}
        self.names = [m.name for m in case.measures]
        self.caps = {"capped": np.array([float(m.max_scale) for m in case.measures]),
                     "uncapped": np.full(len(case.measures), np.inf)}
        self.b = {m: np.array([Mt.credit(self.cm, iv, m, self.h) for iv in case.measures]) for m in METRICS}
        self.B = {m: Mt.target(self.cm, self.pathway, m, self.h) for m in METRICS}
        self.psi = {m: Mt.co2_pulse_effect(self.cm, m, self.h) for m in METRICS}
        ch4_path = M.species_pathway(self.pathway, ["CH4"])
        self.B_ch4 = {m: Mt.target(self.cm, ch4_path, m, self.h) for m in METRICS}
        self.responses = [iv.response_signal(self.cm) for iv in case.measures]
        self.dte = self.pathway.response(self.cm)
        self._Q = None

    @property
    def Q(self) -> F.Quadratic:
        """the upstream residual warming int_0^TH dT_net^2 dt, exact (rpwork.fastint)."""
        if self._Q is None:
            self._Q = F.Quadratic(self.dte, self.responses, self.h)
        return self._Q

    def coverage(self, m: str, caps: str) -> float:
        c = self.caps[caps]
        if not np.all(np.isfinite(c)):
            return float("inf")
        return float(np.maximum(self.b[m], 0.0) @ c) / self.B[m]

    def net(self, alpha, t) -> np.ndarray:
        out = self.dte.eval(t)
        for a, r in zip(alpha, self.responses):
            if a:
                out = out + a * r.eval(t)
        return out

    def cum_net(self, alpha, t) -> np.ndarray:
        out = self.dte.definite(t)
        for a, r in zip(alpha, self.responses):
            if a:
                out = out + a * r.definite(t)
        return out

    def evaluate(self, alpha) -> dict:
        """the reported outputs of one portfolio: E under each metric, residual warming, peak."""
        alpha = np.asarray(alpha, float)
        t = np.linspace(0.0, self.h, PEAK_GRID)
        net = self.net(alpha, t)
        dev = self.Q(alpha)
        out = {f"E_{m}": float(alpha @ self.b[m]) / self.B[m] for m in METRICS}
        out.update(residual_warming_K2_yr=dev, residual_warming_share=dev / self.Q.c0,
                   peak_abs_dT_net_mK=1e3 * float(np.max(np.abs(net))), dT_net_TH_mK=1e3 * float(net[-1]),
                   cost_bn_usd=self.cost(alpha) / 1e9)
        return out

    def cost(self, alpha) -> float:
        return float(sum(m.cost(float(a)) for m, a in zip(self.measures["capped"], alpha)))

    def cost_shares(self, alpha) -> np.ndarray:
        c = np.array([m.cost(float(a)) for m, a in zip(self.measures["capped"], alpha)])
        return c / c.sum()


@lru_cache(maxsize=None)
def problem(ch4: str, horizon: float) -> Problem:
    return Problem(ch4, horizon)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
