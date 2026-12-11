"""Shared set-up of WP12: agricultural application, robustness and policy benchmark (validation
tier 6).

Case: the agricultural case (rpwork.models.agriculture_case: pathway, measures, unit costs,
caps, power cost gamma = 1.6; methane removal on CH4_gas), AR6M non-fossil methane, all measures at
t = 0 Horizons 20-150 yr as WP5-WP10 (the robustness range).

Steps:
  1. summary.py     reporting list per metric, incl. translated credits (unit level = rpwork.translation.translate for every agricultural measure and
                    gas; portfolio level = credit_i = alpha_i / D_{i,m} t CO2-e in the gas-metric
                    unit of m, GWP for CRF, GTP for dT, iGTP for CT, summing to B_E,m / Psi_m)
  2. robustness.py  one-at-a-time perturbation of the seven uncertainty parameters at the ends of their
                    ranges (rpwork.perturb.FIG4_PARAMS); cost, shares, attainability,
                    no-regret set
  3. validation.py  tier 6: translated ratios with AR5 (28/265) and AR6 GWP100; an AR5-configured
                    model against AR5 Table 8.7 / Table 8.A.1
  4. tiers.py       six-tier validation summary
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from rpwork import metrics as Mt
from rpwork import models as M
from rpwork import solvers as S

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results"
FIG = HERE / "figures"
WP2 = ROOT / "WP02_multigas_atlas" / "results"
WP3 = ROOT / "WP03_translation_layer" / "results"
WP5 = ROOT / "WP05_metrics_attainability" / "results"
WP6 = ROOT / "WP06_optimal_robust_portfolios" / "results"
WP7 = ROOT / "WP07_noregret_fixed_mixes" / "results"
WP8 = ROOT / "WP08_multibasket_rules" / "results"
WP1 = ROOT / "WP01_corrected_baseline" / "results"
HORIZONS = (20.0, 30.0, 50.0, 75.0, 100.0, 120.0, 150.0)
METRICS = Mt.METRICS                         # ("CRF", "dT", "CT")
GASES = ("CH4", "N2O")
#: alpha_R with caps at 20 and 50 yr only, without caps at every TH
ROBUST_CAPPED_TH = (20.0, 50.0)
ZERO_REL = 1e-6                              # WP7: deployed = alpha_i > 1e-6 x largest deployment
GT = 1e12                                    # kg per Gt
MT = 1e9                                     # kg per Mt

CASE = M.agriculture_case()
NAMES = [m.name for m in CASE.measures]


def closed_form(measures, b, B, caps) -> Optional[np.ndarray]:
    """Least-cost alpha for one constraint b.alpha >= B, common power cost (closed form;
    as WP6 optima.closed_form). None if unattainable within caps."""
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


def deployed(alpha) -> np.ndarray:
    a = np.asarray(alpha, float)
    top = float(np.max(a)) if a.size else 0.0
    return a > ZERO_REL * top if top > 0 else np.zeros(a.shape, bool)


def cost(measures, alpha) -> float:
    return float(S.total_cost(measures, np.asarray(alpha, float)))


def cost_shares(measures, alpha) -> np.ndarray:
    c = np.array([m.cost(float(a)) for m, a in zip(measures, alpha)])
    return c / c.sum()


def credits_targets(cm, measures, pathway, h) -> tuple:
    b = {m: np.array([Mt.credit(cm, iv, m, h) for iv in measures]) for m in METRICS}
    B = {m: float(Mt.target(cm, pathway, m, h)) for m in METRICS}
    return b, B


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def wp6_optima() -> pd.DataFrame:
    o = pd.read_csv(WP6 / "optima.csv")
    return o[o.ch4 == "non_fossil"].copy()


def wp6_robust() -> pd.DataFrame:
    r = pd.read_csv(WP6 / "robust.csv")
    return r[r.ch4 == "non_fossil"].copy()


def alpha_of(row) -> np.ndarray:
    return np.array([float(row[f"alpha_{n}_Mt"]) for n in NAMES]) * MT


def credits_of(row) -> np.ndarray:
    return np.array([float(row[f"b_{n}"]) for n in NAMES])


def report_rows(o: pd.DataFrame) -> pd.DataFrame:
    """Reporting rule: capped optimum where attainable, otherwise the uncapped least-cost portfolio."""
    rows = []
    for (h, m), g in o.groupby(["horizon_yr", "metric"]):
        g = g.set_index("caps")
        use = "capped" if bool(g.loc["capped", "attainable"]) else "uncapped"
        r = g.loc[use].copy()
        r["reported"] = use
        r["coverage_capped"] = float(g.loc["capped", "coverage"])
        rows.append(r)
    return pd.DataFrame(rows).reset_index(drop=True)
