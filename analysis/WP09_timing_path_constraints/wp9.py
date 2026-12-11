"""Shared set-up of WP9, deployment-timing part. Agricultural case of the upstream cipo model
(as WP6), AR6M non-fossil methane. Decision times every 10 yr from 0 to before TH (upstream
spacing). Sensitivity runs with 5-yr spacing or rate caps are not done. No rate caps and no
per-period budget (as the upstream fig5 case).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from rpwork import dynamic_metric as DM
from rpwork import metrics as Mt
from rpwork import models as M

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
FIG = HERE / "figures"
WP6_OUT = HERE.parent / "WP06_optimal_robust_portfolios" / "results"
HORIZONS = (20.0, 30.0, 50.0, 75.0, 100.0, 120.0, 150.0)
METRICS = Mt.METRICS
CAPS = ("capped", "uncapped")
CH4 = "non_fossil"
PATH_TH = (50.0, 100.0)          # representative horizons of the path-constraint frontiers
N_PATH = 10                      # points per frontier
SERIES_T = np.arange(0.0, 201.0, 1.0)
#: Solver vs closed form. The closed form is exact and is what is reported. The numerical solver,
#: started from an LP point, is an independent check: it must pass rpwork's KKT test and come
#: within COST_RTOL of the closed-form cost. With up to 90 variables and a cost that depends only
#: on totals (flat along start-time splits), SLSQP stops up to ~1e-5 above the optimum.
COST_RTOL = 1e-4


def times_for(h: float) -> np.ndarray:
    return np.arange(0.0, h, 10.0)


@lru_cache(maxsize=None)
def schedule(h: float, capped: bool = True) -> DM.MetricSchedule:
    case = M.agriculture_case(ch4=CH4)
    ms = case.measures if capped else M.without_caps(case.measures)
    return DM.MetricSchedule(case.model, ms, case.pathway, h, times_for(h))


def names():
    return [m.name for m in M.agriculture_case(ch4=CH4).measures]


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
