"""WP9 step 2b: the cost of imposing path constraints, and residual warming against cost
(the cost of imposing path constraints).

For TH in wp9.PATH_TH, each metric m, with caps (non-fossil methane), dT_target = 0:
  upper   min cost s.t. metric-m neutrality and dT_net(t) <= dT_max on [0, TH]      (eq. 33)
  band    min cost s.t. neutrality and |dT_net(t)| <= eps on [0, TH]              (eq. 34)
  lower   min cost s.t. neutrality and dT_net(t) >= -delta on [0, TH]              (eq. 35)
The level is swept from the smallest attainable value (LP, MetricSchedule.min_level) to the
value of the least-cost schedule without the constraint, wp9.N_PATH points (no
fixed values, "cost vs constraint" frontier). The first point is set a small
margin above the LP bound, where the constraint set has an interior.
Residual warming against cost: min int_0^TH dT_net^2 dt s.t. neutrality, caps and cost <= K
(eq. 32 with J = residual warming), K from C*_m (timing free) to the cost of the unconstrained
residual-warming minimiser.

Outputs (results/): path_frontier.csv, residual_frontier.csv, path_meta.json.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

import wp9 as W

MARGIN = 0.02            # first sweep point: bound + 2 % of the sweep range


def main() -> int:
    t0 = time.time()
    rows, rrows, worst_kkt = [], [], 0.0
    for h in W.PATH_TH:
        D = W.schedule(h, True)
        for m in W.METRICS:
            v0, _ = D.best_start_closed_form(m, True)
            ev0 = D.evaluate(v0)
            c0 = ev0["cost"]
            free = {"upper": ev0["max_overshoot"], "band": ev0["peak_abs"], "lower": ev0["max_undershoot"]}
            for kind in ("upper", "band", "lower"):
                lo = D.min_level(m, kind, True)
                hi = free[kind]
                if hi <= lo * (1 + 1e-9) + 1e-12:
                    continue
                for j, lev in enumerate(np.linspace(lo + MARGIN * (hi - lo), hi, W.N_PATH)):
                    path = {"upper": dict(upper=lev), "band": dict(band=lev), "lower": dict(lower=-lev)}[kind]
                    sol = D.min_cost([m], True, path=path)
                    worst_kkt = max(worst_kkt, float(sol.kkt["stationarity"]))
                    ev = D.evaluate(sol.v)
                    rows.append(dict(horizon_yr=h, metric=m, kind=kind, j=j, level_mK=1e3 * lev,
                                     bound_mK=1e3 * lo, free_mK=1e3 * hi, cost_bn_usd=sol.cost / 1e9,
                                     cost_rel=sol.cost / c0, residual_warming_share=ev["residual_warming_share"],
                                     peak_abs_mK=1e3 * ev["peak_abs"], max_overshoot_mK=1e3 * ev["max_overshoot"],
                                     max_undershoot_mK=1e3 * ev["max_undershoot"],
                                     kkt_stationarity=float(sol.kkt["stationarity"])))
            # residual warming against cost
            free_res = D.min_residual(m, True, v0=v0)
            k_hi = free_res["cost"]
            for j, K in enumerate(np.geomspace(c0 * (1 + 1e-3), max(k_hi, c0 * 1.001), W.N_PATH)):
                r = D.min_residual(m, True, budget=K, v0=v0)
                rrows.append(dict(horizon_yr=h, metric=m, j=j, K_bn_usd=K / 1e9, K_rel=K / c0,
                                  residual_warming_share=r["W"] / D.Q.c0, cost_bn_usd=r["cost"] / 1e9,
                                  neutrality=r["neutrality"], success=r["success"]))
            rrows.append(dict(horizon_yr=h, metric=m, j=-1, K_bn_usd=c0 / 1e9, K_rel=1.0,
                              residual_warming_share=ev0["residual_warming_share"], cost_bn_usd=c0 / 1e9,
                              neutrality=1.0, success=True))
            print(f"  TH {h:5.0f} {m:4s} done ({time.time() - t0:.0f} s)", flush=True)
    pf, rf = pd.DataFrame(rows), pd.DataFrame(rrows)
    pf.to_csv(W.OUT / "path_frontier.csv", index=False)
    rf.to_csv(W.OUT / "residual_frontier.csv", index=False)
    ok_r = rf[rf.j >= 0]
    meta = dict(max_kkt=worst_kkt, residual_failures=int((~ok_r.success).sum()),
                residual_min_neutrality=float(ok_r.neutrality.min()),
                residual_budget_excess=float((ok_r.cost_bn_usd / ok_r.K_bn_usd - 1).max()),
                seconds=time.time() - t0)
    W.write_json(W.OUT / "path_meta.json", meta)
    print(pf.groupby(["horizon_yr", "metric", "kind"]).agg(bound=("bound_mK", "first"), free=("free_mK", "first"),
                                                           cost_at_bound=("cost_rel", "first")).round(3).to_string())
    print(f"  max KKT {worst_kkt:.1e}; residual frontier failures {meta['residual_failures']}")
    print("path done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
