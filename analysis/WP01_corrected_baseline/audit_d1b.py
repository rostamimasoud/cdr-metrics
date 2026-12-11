"""Main-text numbers that only the WP1 audit harness produced, under AR6M.

Ports WP1/audit_baseline.py (single-measure capacity ratios 2.4-9.4x, peak
net cooling and its year, minimum-peak solution 6.0 mK / +41 %, permanent-only
comparison) for both methane conventions. Writes results/<ch4>/audit.json.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from cipo import Portfolio

from rpwork.models import UNIT_COSTS, agriculture_case

HERE = Path(__file__).resolve().parent


def audit(ch4: str) -> dict:
    case = agriculture_case(ch4)
    p = Portfolio(case.model, case.measures, case.pathway, horizon=100.0)
    r = p.minimise_cost(neutral=True)
    ana = p.analytic_power_cost_solution()
    b, be = p.cooling_vector(), p.cumulative_warming()
    caps = np.array([iv.max_scale for iv in case.measures])
    i_beccs = p.names.index("beccs")
    perm_cost = be / b[i_beccs] * UNIT_COSTS["beccs"] / 1000.0
    t = np.linspace(0.0, 100.0, 1001)
    net = p.net_temperature(r.alpha, t)
    noaction = case.pathway.temperature(case.model, t)
    peak = p.minimise_peak(neutral=True)
    cooling = r.alpha * b
    return {
        "ch4_convention": ch4,
        "solver_success": bool(r.success),
        "cost_usd": float(r.cost),
        "analytic_cost_relative_difference": float(abs(r.cost - ana.cost) / ana.cost),
        "target_K_yr": float(be),
        "deployment_Gt": {n: float(a / 1e12) for n, a in zip(p.names, r.alpha)},
        "cooling_share": {n: float(c / cooling.sum()) for n, c in zip(p.names, cooling)},
        "capacity_utilisation": {n: float(a / c) for n, a, c in zip(p.names, r.alpha, caps)},
        "kkt_relative_spread": float(p.kkt_report(r.alpha)["relative_spread"]),
        "permanent_only_cost_usd": float(perm_cost),
        "saving_vs_permanent_pct": float(100 * (1 - r.cost / perm_cost)),
        "single_measure_required_to_capacity_ratio": {n: float(be / bi / c) for n, bi, c in zip(p.names, b, caps)},
        "single_measure_ratio_range": [float(np.min(be / b / caps)), float(np.max(be / b / caps))],
        "peak_noaction_mK_0p1yr_grid": float(noaction.max() * 1e3),
        "min_net_mK_0p1yr_grid": float(net.min() * 1e3),
        "min_net_year": float(t[net.argmin()]),
        "minimum_peak_neutral": {"success": bool(peak.success), "peak_mK": float(peak.peak * 1e3),
                                 "cost_premium_pct": float(100 * (peak.cost / r.cost - 1))},
        "ch4_cumulative_effect": methane_cumulative(case.model),
    }


def methane_cumulative(cm) -> dict:
    """Peak and sign change of iAGTP_CH4(t) for a 1 kg pulse (README 'new finding').

    Under the non-fossil convention the net -0.69 kg CO2 uptake is permanent,
    so iAGTP_CH4 peaks and later turns negative; under gas-only it rises
    monotonically to a finite limit.
    """
    f = lambda t: float(cm.iagtp("CH4", t))  # noqa: E731
    t = np.geomspace(1.0, 1e5, 2001)
    v = np.array([f(x) for x in t])
    i = int(v.argmax())
    out = {"limit_K_yr_per_kg": float(cm.iagtp_limit("CH4"))}  # -inf under non-fossil
    if i == len(t) - 1:  # monotone up to 1e5 yr: no interior peak, no sign change
        return {**out, "peak_year": None, "peak_over_limit": None, "sign_change_year": None}
    pk = minimize_scalar(lambda x: -f(x), bounds=(t[i - 1], t[i + 1]), method="bounded",
                         options={"xatol": 1e-3})
    zero = brentq(f, pk.x, t[-1], xtol=1e-3) if v[-1] < 0 else None
    lim = out["limit_K_yr_per_kg"]
    # Gas-only: a shallow overshoot of the finite limit (~0.26 % near 1650 yr,
    # late AGTP slightly negative), not a sign change.
    over = float(-pk.fun / lim - 1) if np.isfinite(lim) else None
    return {**out, "peak_year": float(pk.x), "peak_K_yr_per_kg": float(-pk.fun),
            "peak_over_limit": over,
            "sign_change_year": None if zero is None else float(zero)}


if __name__ == "__main__":
    for ch4 in ("non_fossil", "gas_only"):
        out = HERE / "results" / ch4
        out.mkdir(parents=True, exist_ok=True)
        rec = audit(ch4)
        (out / "audit.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(ch4, f"cost {rec['cost_usd']/1e12:.3f} T$, saving {rec['saving_vs_permanent_pct']:.1f}%, "
              f"ratio {rec['single_measure_ratio_range'][0]:.2f}-{rec['single_measure_ratio_range'][1]:.2f}, "
              f"min net {rec['min_net_mK_0p1yr_grid']:.1f} mK at {rec['min_net_year']} yr, "
              f"min-peak {rec['minimum_peak_neutral']['peak_mK']:.2f} mK +{rec['minimum_peak_neutral']['cost_premium_pct']:.0f}%, "
              f"CH4 cumulative peak {rec['ch4_cumulative_effect']['peak_year']} yr, "
              f"sign change {rec['ch4_cumulative_effect']['sign_change_year']} yr")
