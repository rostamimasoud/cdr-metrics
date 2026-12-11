"""Shared set-up of WP7: no-regret measures and fixed-mix scaling.

WP7 needs no new optimisation. It works on the WP6 portfolios (all measures at t = 0, option A):
  alpha*_m   metric-specific least-cost portfolios (WP6 optima.csv, closed form), recomputed here in
             closed form as a check (checks.py);
  alpha_R    simultaneous-compliance portfolios (WP6 robust.csv), where they were solved (capped at
             20 and 50 yr, uncapped at every TH);
and on the WP9 schedules (deployment timing free) for the no-regret set under that assumption.

Deployed (eq. 19 as written): alpha_i > 0; numerically, alpha_i > ZERO_REL x the
largest deployment of the same portfolio, which removes only solver residue in alpha_R (the
closed-form alpha*_m have exact zeros where b_{i,m} <= 0).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rpwork import metrics as Mt
from rpwork import models as M
from rpwork import solvers as S

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
FIG = HERE / "figures"
WP6 = HERE.parent / "WP06_optimal_robust_portfolios" / "results"
WP9 = HERE.parent / "WP09_timing_path_constraints" / "results"
HORIZONS = (20.0, 30.0, 50.0, 75.0, 100.0, 120.0, 150.0)
METRICS = Mt.METRICS
CH4_CASES = ("non_fossil", "gas_only")
CAPS = ("capped", "uncapped")
ZERO_REL = 1e-6


def names():
    return [m.name for m in M.agriculture_case().measures]


NAMES = names()


def measures(ch4: str, caps: str):
    ms = M.agriculture_case(ch4=ch4).measures
    return ms if caps == "capped" else M.without_caps(ms)


def caps_vector(ch4: str, caps: str) -> np.ndarray:
    return S.caps_of(measures(ch4, caps))


def optima() -> pd.DataFrame:
    return pd.read_csv(WP6 / "optima.csv")


def robust() -> pd.DataFrame:
    return pd.read_csv(WP6 / "robust.csv")


def alpha_of(row) -> np.ndarray:
    """Deployment vector (kg) from a WP6 / WP9 row with alpha_<name>_Mt columns."""
    return np.array([float(row[f"alpha_{n}_Mt"]) for n in NAMES]) * 1e9


def credits_of(row) -> np.ndarray:
    return np.array([float(row[f"b_{n}"]) for n in NAMES])


def deployed(alpha) -> np.ndarray:
    a = np.asarray(alpha, float)
    top = float(np.max(a)) if a.size else 0.0
    return a > ZERO_REL * top if top > 0 else np.zeros(a.shape, bool)


def schedule(h: float, capped: bool):
    """The WP9 problem (rpwork.dynamic_metric.MetricSchedule, decision times every 10 yr before TH,
    as WP9 wp9.schedule) for the start-dependent credits b_{i,m}(t_n)."""
    from rpwork import dynamic_metric as DM
    case = M.agriculture_case()
    ms = case.measures if capped else M.without_caps(case.measures)
    return DM.MetricSchedule(case.model, ms, case.pathway, h, np.arange(0.0, h, 10.0))


def schedule_vector(dep: pd.DataFrame, h: float, caps: str, metric: str, D) -> np.ndarray:
    """u_{i,n} of a WP9 least-cost schedule (deployment.csv) as the flat vector of D (kg)."""
    d = dep[(dep.horizon_yr == h) & (dep.caps == caps) & (dep.schedule == metric)]
    u = np.zeros((D.N, D.T))
    for _, r in d.iterrows():
        i = NAMES.index(r.measure)
        k = int(np.flatnonzero(np.isclose(D.times, r.start_yr))[0])
        u[i, k] += float(r.u_Mt) * 1e9
    return u.ravel()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
