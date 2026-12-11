"""WP9 step 4: the metric-Pareto frontier.

Following the epsilon-constraint method used for the cost against residual-warming
frontier: on a grid of the normalised compensation levels eps = (eps_CRF, eps_dT, eps_CT)
solve
    C(eps) = min_alpha sum_i C_i(alpha_i)  s.t.  B_m(alpha; TH) >= eps_m B_E,m(TH) for every m,
    0 <= alpha <= caps,
no further screening; two-dimensional slices are used for figures only.
Grid: eps_m in {0, 0.1, ..., 1.0} for every m (1,331 points), the same step as for theta; the
range covers no compensation to neutrality under each metric. eps_m = 0 keeps the row B_m >= 0
(eq. 36 compares B_m, not E_m above a floor), so it binds only where some b_{i,m} < 0.
Why no screening is needed: the cost is strictly convex in alpha (gamma = 1.6, every unit cost > 0),
so each eps-constraint problem has a unique minimiser; any alpha' with C(alpha') <= C(alpha*) and
B_m(alpha') >= B_m(alpha*) for all m is feasible for the same eps, hence C(alpha') = C(alpha*) and
alpha' = alpha*. Every solved grid point is therefore in the set P of eq. 36.
Infeasible within caps: the LP maximum of min_m E_m / eps_m (rpwork.solvers.max_coverage) is < 1;
reported, not solved.

Outputs (results/): pareto.csv (one row per TH, caps, eps), pareto_meta.json.
"""
from __future__ import annotations

import itertools
import sys
import time

import numpy as np
import pandas as pd

import static as ST
from rpwork import solvers as S

LEVELS = np.round(np.arange(0.0, 1.0 + 1e-9, ST.GRID_STEP), 10)


def solve_point(P, caps, eps):
    ms, up = P.measures[caps], P.caps[caps]
    rows = [(P.b[m], e * P.B[m]) for m, e in zip(ST.METRICS, eps)]
    pos = [k for k, e in enumerate(eps) if e > 0]
    if not pos:
        return dict(feasible=True, coverage=np.inf, alpha=np.zeros(len(ms)), kkt=0.0, binding="")
    if caps == "capped":
        A = np.array([P.b[m] / P.B[m] for m in ST.METRICS])
        t, _ = S.max_coverage(A[pos], np.array([eps[k] for k in pos]), upper=up, t_max=10.0)
        # eps = 0 rows (B_m >= 0) checked by the solve itself
        if t < 1.0:
            return dict(feasible=False, coverage=float(t), alpha=None, kkt=np.nan, binding="")
    else:
        t = np.inf
    sol = S.min_cost(ms, rows, upper=up)
    binding = ",".join(m for m, sl, (_, c) in zip(ST.METRICS, sol.slack, rows)
                       if sl <= 1e-7 * max(abs(P.B[m]), 1e-300) and (c > 0 or sl <= 1e-12 * abs(P.B[m])))
    return dict(feasible=True, coverage=float(t), alpha=sol.alpha, kkt=float(sol.kkt["stationarity"]),
                binding=binding)


def main() -> int:
    t0 = time.time()
    rows, worst = [], 0.0
    for h in ST.HORIZONS:
        P = ST.static(h)
        for caps in ST.CAPS:
            for eps in itertools.product(LEVELS, repeat=3):
                r = solve_point(P, caps, eps)
                row = dict(horizon_yr=h, caps=caps, **{f"eps_{m}": e for m, e in zip(ST.METRICS, eps)},
                           feasible=r["feasible"], coverage=r["coverage"], kkt_stationarity=r["kkt"],
                           binding=r["binding"])
                if r["feasible"]:
                    a = r["alpha"]
                    worst = max(worst, r["kkt"])
                    row.update(cost_bn_usd=P.cost(a) / 1e9, **{f"E_{m}": v for m, v in P.E(a).items()},
                               **{f"alpha_{n}_Mt": x / ST.MT for n, x in zip(ST.NAMES, a)})
                else:
                    row["cost_bn_usd"] = np.inf
                rows.append(row)
            print(f"  TH {h:5.0f} {caps:8s} done ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ST.OUT / "pareto.csv", index=False)
    feas = df[df.feasible]
    meta = dict(n_points=int(len(df)), n_feasible=int(len(feas)), max_kkt=worst, seconds=time.time() - t0,
                zero_rows_binding=int(sum(1 for _, r in feas.iterrows() for m in ST.METRICS
                                          if r[f"eps_{m}"] == 0 and m in str(r.binding).split(","))),
                infeasible_by_th={f"{h:g}": int((~df[(df.horizon_yr == h) & (df.caps == "capped")].feasible).sum())
                                  for h in ST.HORIZONS})
    ST.W.write_json(ST.OUT / "pareto_meta.json", meta)
    one = df[(df.eps_CRF == 1.0) & (df.eps_dT == 1.0) & (df.eps_CT == 1.0)]
    print(one[["horizon_yr", "caps", "feasible", "coverage", "cost_bn_usd", "binding"]].to_string())
    print(meta)
    print("pareto done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
