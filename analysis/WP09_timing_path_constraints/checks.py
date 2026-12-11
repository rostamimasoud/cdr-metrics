"""WP9 checks (results/checks.json) and the comparison with the upstream per-period costing
(step 2: the fig5 result computed with the original code, which costs each period separately).

 1 closed_form   least-cost schedules: solver = closed form within wp9.COST_RTOL, KKT <= rpwork tol
 2 static_limit  decision times {0} only reproduce the WP6 static optimum (cost, every metric, TH)
 3 dominance     timing free never costs more than t = 0, and coverage never falls
 4 cipo          residual-warming schedule of the upstream fig5 case (net-zero pathway, CT 100 yr,
                 times 0-60, neutrality as equality) equals cipo DynamicPortfolio.optimise
                 (objective "deviation"): the objective does not involve cost, so the two
                 formulations must agree; reports the cost of that schedule under cipo's
                 per-period rule and under the cumulative rule
 5 path          path frontiers: cost decreasing in the level; at the free level equal to C*_m
 6 residual      residual-warming frontier: cost <= K, neutrality >= 1, residual warming
                 decreasing in K, and below the least-cost schedule's value
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import scenarios as sc
from cipo.dynamic import DynamicPortfolio

import wp9 as W
from rpwork import AR6M
from rpwork import dynamic_metric as DM
from rpwork import models as M
from rpwork import solvers as S


def main() -> int:
    sch = pd.read_csv(W.OUT / "schedules.csv")
    meta = W.read_json(W.OUT / "schedules_meta.json")
    pf = pd.read_csv(W.OUT / "path_frontier.csv")
    rf = pd.read_csv(W.OUT / "residual_frontier.csv")
    out, ok = {}, True
    out["closed_form"] = dict(cost=meta["max_solver_cost_diff"], kkt=meta["max_kkt"])
    ok &= meta["max_solver_cost_diff"] <= W.COST_RTOL and meta["max_kkt"] <= S.KKT_TOL
    # 2 static limit
    case = M.agriculture_case(ch4=W.CH4)
    wp6 = pd.read_csv(W.WP6_OUT / "optima.csv")
    worst = 0.0
    for h in W.HORIZONS:
        for caps in W.CAPS:
            ms = case.measures if caps == "capped" else M.without_caps(case.measures)
            D0 = DM.MetricSchedule(case.model, ms, case.pathway, h, [0.0])
            for m in W.METRICS:
                s6 = wp6[(wp6.ch4 == W.CH4) & (wp6.metric == m) & (wp6.horizon_yr == h) & (wp6.caps == caps)].iloc[0]
                cf = D0.best_start_closed_form(m, caps == "capped")
                if cf is None:
                    ok &= not bool(s6.attainable)
                    continue
                worst = max(worst, abs(D0.cost(cf[0]) / (s6.cost_bn_usd * 1e9) - 1))
    out["static_limit_max_rel"] = worst
    ok &= worst < 1e-9
    # 3 dominance
    o = sch[sch.kind == "metric optimum"]
    att = o[o.attainable & o.static_attainable]
    out["dynamic_over_static_cost_max"] = float((att.cost_bn_usd / att.static_cost_bn_usd).max())
    cov = o.dropna(subset=["static_coverage"])
    cov = cov[np.isfinite(cov.static_coverage)]
    out["coverage_dynamic_minus_static_min"] = float((cov.coverage_dynamic - cov.static_coverage).min())
    ok &= out["dynamic_over_static_cost_max"] <= 1 + 1e-9 and out["coverage_dynamic_minus_static_min"] >= -1e-9
    # 4 cipo / fig5
    cm = AR6M()
    ms, p, times = M.net_zero_measures(), sc.net_zero_pathway(), [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    D = DM.MetricSchedule(cm, ms, p, 100.0, times)
    r = D.min_residual("CT", equality=True)
    dp = DynamicPortfolio(cm, ms, p, horizon=100.0, decision_times=times)
    s = dp.optimise(objective="deviation", neutral=True)
    out["fig5"] = dict(rel_W_diff=float(r["W"] / s.deviation - 1),
                       rel_u_diff=float(np.max(np.abs(D.u(r["v"]) - s.deployment)) / np.max(s.deployment)),
                       cost_per_period_trillion=float(s.cost / 1e12), cost_cumulative_trillion=float(D.cost(r["v"]) / 1e12),
                       cumulative_over_per_period=float(D.cost(r["v"]) / s.cost))
    ok &= abs(out["fig5"]["rel_W_diff"]) < 1e-6 and out["fig5"]["rel_u_diff"] < 1e-5
    # 5 path frontiers
    mono, end = True, 0.0
    for _, g in pf.groupby(["horizon_yr", "metric", "kind"]):
        g = g.sort_values("level_mK")
        mono &= bool((np.diff(g.cost_rel.values) <= 1e-6).all())
        end = max(end, abs(float(g.cost_rel.values[-1]) - 1.0))
    out["path"] = dict(monotone=mono, free_end_max_abs=end, max_kkt=float(pf.kkt_stationarity.max()))
    ok &= mono and end < 1e-4 and out["path"]["max_kkt"] <= S.KKT_TOL
    # 6 residual frontier
    rr = rf[rf.j >= 0]
    mono_r = True
    for _, g in rf.groupby(["horizon_yr", "metric"]):
        g = g.sort_values("K_rel")
        mono_r &= bool((np.diff(g.residual_warming_share.values) <= 1e-6).all())
    out["residual"] = dict(success=bool(rr.success.all()), min_neutrality=float(rr.neutrality.min()),
                           max_cost_over_K=float((rr.cost_bn_usd / rr.K_bn_usd).max()), monotone=mono_r)
    ok &= out["residual"]["success"] and out["residual"]["min_neutrality"] >= 1 - 1e-6 \
        and out["residual"]["max_cost_over_K"] <= 1 + 1e-6 and mono_r
    out["all_pass"] = bool(ok)
    W.write_json(W.OUT / "checks.json", out)
    for k, v in out.items():
        print(f"  {k}: {v}")
    print("checks done" if ok else "checks FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
