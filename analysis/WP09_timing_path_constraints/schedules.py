"""WP9 step 1-2a: metric-specific least-cost schedules with free deployment timing, attainability,
and the simultaneous-compliance schedule.

For each TH and cap variant (non-fossil methane):
  * coverage with timing free (LP), per metric and for all three metrics at once;
  * least-cost schedule per metric: closed form (each measure at its best start time,
    rpwork.dynamic_metric module docstring) and rpwork.dynamic_metric.MetricSchedule.min_cost
    (KKT-checked); reported schedule = closed form, the two must agree (wp9.COST_RTOL);
  * simultaneous-compliance schedule (all three metrics; eq. 16 with timing) by min_cost,
    wherever it is attainable, and the cost of metric ambiguity dC_amb = C(alpha_R) - min_m C*_m;
  * diagnostics of each schedule: residual warming, peak |dT_net|, maximum overshoot and
    undershoot on [0, TH], dT_net(TH), E under every metric;
  * the static (t = 0) results of WP6 alongside for comparison.

Outputs (results/): schedules.csv (one row per schedule), deployment.csv (u_{i,n}),
series.csv.gz (dT_net(t), t = 0..200), schedules_meta.json.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

import wp9 as W
from rpwork import solvers as S


def row_for(D, v, key, kind, names):
    ev = D.evaluate(v)
    r = dict(key, kind=kind, cost_bn_usd=ev["cost"] / 1e9, residual_warming_share=ev["residual_warming_share"],
             peak_abs_mK=1e3 * ev["peak_abs"], max_overshoot_mK=1e3 * ev["max_overshoot"],
             max_undershoot_mK=1e3 * ev["max_undershoot"], dT_net_TH_mK=1e3 * ev["dT_net_TH"],
             **{f"E_{m}": ev[f"E_{m}"] for m in W.METRICS})
    u = D.u(v)
    tot = u.sum(axis=1)
    for n, a, row in zip(names, tot, u):
        r[f"alpha_{n}_Mt"] = a / 1e9
        r[f"start_{n}_yr"] = float(D.times @ row / a) if a > 0 else np.nan   # deployment-weighted
    return r


def main() -> int:
    t0 = time.time()
    W.OUT.mkdir(exist_ok=True)
    names = W.names()
    wp6 = pd.read_csv(W.WP6_OUT / "optima.csv")
    wp6 = wp6[wp6.ch4 == W.CH4]
    rows, dep, ser, worst_cost, worst_kkt = [], [], [], 0.0, 0.0
    for h in W.HORIZONS:
        for caps in W.CAPS:
            D = W.schedule(h, caps == "capped")
            key = dict(horizon_yr=h, caps=caps)
            cov = {m: D.coverage([m], caps == "capped") for m in W.METRICS}
            cov_all = D.coverage(list(W.METRICS), caps == "capped")
            cstar = {}
            for m in W.METRICS:
                k = dict(key, metric=m, coverage_dynamic=cov[m])
                s6 = wp6[(wp6.metric == m) & (wp6.horizon_yr == h) & (wp6.caps == caps)].iloc[0]
                k.update(static_attainable=bool(s6.attainable), static_cost_bn_usd=s6.cost_bn_usd,
                         static_coverage=s6.coverage)
                cf = D.best_start_closed_form(m, caps == "capped")
                if cf is None:
                    rows.append(dict(k, kind="metric optimum", attainable=False))
                    continue
                v, starts = cf
                sol = D.min_cost([m], caps == "capped")
                d = abs(sol.cost / D.cost(v) - 1.0)
                if d > W.COST_RTOL:
                    raise S.SolverError(f"{h} {caps} {m}: solver vs closed form cost {d:.2e}")
                worst_cost, worst_kkt = max(worst_cost, d), max(worst_kkt, float(sol.kkt["stationarity"]))
                cstar[m] = D.cost(v)
                r = row_for(D, v, dict(k, attainable=True, solver_cost_diff=d,
                                       kkt_stationarity=float(sol.kkt["stationarity"])), "metric optimum", names)
                rows.append(r)
                for i, n in enumerate(names):
                    for j, tn in enumerate(D.times):
                        if D.u(v)[i, j] > 0:
                            dep.append(dict(key, schedule=m, measure=n, start_yr=tn, u_Mt=D.u(v)[i, j] / 1e9))
                for t, x in zip(W.SERIES_T, D.net(v, W.SERIES_T)):
                    ser.append(dict(key, schedule=m, t_yr=t, dT_net_K=float(x)))
            # simultaneous compliance with timing
            k = dict(key, metric="all three", coverage_dynamic=cov_all)
            if cov_all >= 1.0:
                sol = D.min_cost(list(W.METRICS), caps == "capped")
                worst_kkt = max(worst_kkt, float(sol.kkt["stationarity"]))
                cmin = min(cstar.values())
                binding = ",".join(m for m, sl in zip(W.METRICS, sol.slack[:3]) if sl <= 1e-7 * abs(D.B[m]))
                r = row_for(D, sol.v, dict(k, attainable=True, kkt_stationarity=float(sol.kkt["stationarity"]),
                                           min_C_star_bn_usd=cmin / 1e9, argmin_metric=min(cstar, key=cstar.get),
                                           dC_amb_bn_usd=(sol.cost - cmin) / 1e9, dC_amb_rel=(sol.cost - cmin) / cmin,
                                           binding=binding), "simultaneous compliance", names)
                rows.append(r)
                for i, n in enumerate(names):
                    for j, tn in enumerate(D.times):
                        if D.u(sol.v)[i, j] > 1e-9 * np.max(sol.v):
                            dep.append(dict(key, schedule="all three", measure=n, start_yr=tn, u_Mt=D.u(sol.v)[i, j] / 1e9))
                for t, x in zip(W.SERIES_T, D.net(sol.v, W.SERIES_T)):
                    ser.append(dict(key, schedule="all three", t_yr=t, dT_net_K=float(x)))
            else:
                rows.append(dict(k, kind="simultaneous compliance", attainable=False))
            print(f"  TH {h:5.0f} {caps:8s} done ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(W.OUT / "schedules.csv", index=False)
    pd.DataFrame(dep).to_csv(W.OUT / "deployment.csv", index=False)
    pd.DataFrame(ser).to_csv(W.OUT / "series.csv.gz", index=False)
    W.write_json(W.OUT / "schedules_meta.json", dict(max_solver_cost_diff=worst_cost, max_kkt=worst_kkt,
                                                     seconds=time.time() - t0))
    opt = df[df.kind == "metric optimum"]
    print(opt.pivot_table(index=["metric", "caps"], columns="horizon_yr", values="cost_bn_usd").round(0).to_string())
    sim = df[(df.kind == "simultaneous compliance") & df.attainable]
    print(sim[["horizon_yr", "caps", "cost_bn_usd", "min_C_star_bn_usd", "argmin_metric", "dC_amb_rel", "binding"]]
          .round(3).to_string(index=False))
    print(f"  solver vs closed form cost {worst_cost:.1e}, max KKT {worst_kkt:.1e}")
    print("schedules done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
