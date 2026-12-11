"""WP6 step 3: simultaneous-compliance portfolio alpha_R, cost of metric ambiguity and the
minimax-shortfall frontier (eqs. 16-18).

  alpha_R = argmin sum_i C_i  s.t.  b_m . alpha >= B_Em for all m       (eq. 16)
            capped at TH = 20 and 50 yr only, uncapped at every TH;
            with caps, existence is checked first: max_alpha min_m E_m (LP) >= 1
  dC_amb  = C(alpha_R) - min_m C*_m                                     (eq. 17)
  alpha_MR(K) = argmin max_m [1 - E_m]_+  s.t.  cost <= K               (eq. 18)
            K from min_m C*_m to C(alpha_R), or, where alpha_R does not exist within capacity,
            to the cost of deploying every measure to its ceiling, 18 points; at every
            TH, capped and uncapped.
Frontier: the shortfall at budget K is found from the dual form K(z) = min cost s.t. E_m >= 1 - z
for all m (rpwork.solvers.min_cost, KKT-checked; K(z) decreases in z, bisection), and the reported
portfolio is that dual solution. rpwork.solvers.minimax_shortfall (eq. 18 as written) is solved at
every K as a cross-check; where it converges the two shortfalls must agree to FRONTIER_TOL. At the
top end the shortfall is 0, or 1 - (largest simultaneous coverage) where alpha_R does not exist.

Outputs (results/): robust.csv, frontier.csv, robust_meta.json.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

import optima as O
import wp6 as W
from rpwork import solvers as S

FRONTIER_TOL = 1e-6       # agreement of frontier shortfall with the dual form
Z_EDGE = 1e-7             # dual search starts this far inside the feasibility edge


def rows_of(P, metrics=W.METRICS):
    return [(P.b[m], P.B[m]) for m in metrics]


def simultaneous_coverage(P, caps) -> float:
    A = np.array([P.b[m] / P.B[m] for m in W.METRICS])
    t, _ = S.max_coverage(A, np.ones(len(W.METRICS)), upper=P.caps[caps], t_max=10.0)
    return float(t)


def dual_solve(P, caps, z):
    """min cost s.t. E_m >= 1 - z for every m (KKT-checked)."""
    rows = [(P.b[m], (1.0 - z) * P.B[m]) for m in W.METRICS]
    return S.min_cost(P.measures[caps], rows, upper=P.caps[caps])


def dual_cost(P, caps, z) -> float:
    """K(z) = min cost s.t. E_m >= 1 - z for every m."""
    return dual_solve(P, caps, z).cost


def shortfall_by_bisection(P, caps, K, z_floor) -> float:
    """Smallest z in [z_floor, 1] with K(z) <= K (K(z) is decreasing in z). Where alpha_R does
    not exist, z_floor = 1 - (largest simultaneous coverage) is the edge of feasibility, at which
    the dual problem degenerates; the search starts Z_EDGE inside it."""
    lo, hi = (z_floor + Z_EDGE if z_floor > 0 else 0.0), 1.0
    if dual_cost(P, caps, lo) <= K:
        return lo
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if dual_cost(P, caps, mid) <= K else (mid, hi)
    return hi


def main() -> int:
    t0 = time.time()
    opt = pd.read_csv(W.OUT / "optima.csv")
    rob_rows, fr_rows, worst = [], [], 0.0
    for ch4 in W.CH4_CASES:
        for h in W.HORIZONS:
            P = W.problem(ch4, h)
            for caps in W.CAPS:
                ms = P.measures[caps]
                o = opt[(opt.ch4 == ch4) & (opt.horizon_yr == h) & (opt.caps == caps)].set_index("metric")
                cstar = {m: o.loc[m, "cost_bn_usd"] * 1e9 for m in W.METRICS if o.loc[m, "attainable"]}
                cmin = min(cstar.values())
                tcov = simultaneous_coverage(P, caps) if caps == "capped" else float("inf")
                exists = tcov >= 1.0
                r = dict(ch4=ch4, horizon_yr=h, caps=caps, simultaneous_coverage=tcov, alpha_R_exists=exists,
                         min_C_star_bn_usd=cmin / 1e9, argmin_metric=min(cstar, key=cstar.get),
                         max_C_star_bn_usd=max(cstar.values()) / 1e9)
                solve_R = exists and (caps == "uncapped" or h in W.ROBUST_CAPPED_TH)
                c_top = None
                if exists:
                    sol = S.min_cost(ms, rows_of(P), upper=P.caps[caps])
                    a = sol.alpha
                    c_R = sol.cost
                    c_top = c_R
                    if solve_R:
                        r.update(O.portfolio_row(P, a, "CT", caps), C_R_bn_usd=c_R / 1e9,
                                 dC_amb_bn_usd=(c_R - cmin) / 1e9, dC_amb_rel=(c_R - cmin) / cmin,
                                 kkt_stationarity=float(sol.kkt["stationarity"]),
                                 binding=",".join(m for m, sl in zip(W.METRICS, sol.slack)
                                                  if sl <= 1e-7 * abs(P.B[m])),
                                 multipliers=",".join(f"{x:.4g}" for x in sol.multipliers))
                        for m in W.METRICS:
                            r[f"cool_share_{m}"] = None
                        for m in W.METRICS:
                            r[f"E_{m}"] = float(a @ P.b[m]) / P.B[m]
                    r["alpha_R_solved"] = bool(solve_R)
                else:
                    r["alpha_R_solved"] = False
                    c_top = P.cost(P.caps[caps])          # every measure at its ceiling
                rob_rows.append(r)
                # frontier
                z_floor = 0.0 if exists else 1.0 - tcov
                for k, K in enumerate(np.linspace(cmin, c_top, W.N_FRONTIER)):
                    mm = S.minimax_shortfall(ms, rows_of(P), K, upper=P.caps[caps])
                    z = mm.extra["shortfall"]
                    zb = shortfall_by_bisection(P, caps, K, z_floor)
                    d = abs(z - zb)
                    if mm.success:
                        worst = max(worst, d)
                        if d > FRONTIER_TOL:
                            raise S.SolverError(f"frontier {ch4} {h} {caps} K={K:.3e}: minimax {z:.6g} vs dual {zb:.6g}")
                    # the reported portfolio is the KKT-checked dual solution at the frontier shortfall
                    a = dual_solve(P, caps, zb).alpha
                    ev = P.evaluate(a)
                    fr_rows.append(dict(ch4=ch4, horizon_yr=h, caps=caps, k=k, K_bn_usd=K / 1e9,
                                        K_rel=K / cmin, shortfall=zb, shortfall_minimax=z,
                                        minimax_success=bool(mm.success), cost_bn_usd=P.cost(a) / 1e9,
                                        **{f"E_{m}": ev[f"E_{m}"] for m in W.METRICS},
                                        **{f"alpha_{n}_Mt": x / 1e9 for n, x in zip(P.names, a)}))
            print(f"  {ch4:10s} TH {h:5.0f} done ({time.time() - t0:.0f} s)", flush=True)
    rob, fr = pd.DataFrame(rob_rows), pd.DataFrame(fr_rows)
    rob = rob.drop(columns=[c for c in rob.columns if c.startswith("cool_share_") and c[11:] in W.METRICS])
    rob.to_csv(W.OUT / "robust.csv", index=False)
    fr.to_csv(W.OUT / "frontier.csv", index=False)
    solved = rob[rob.alpha_R_solved]
    meta = dict(max_frontier_minimax_vs_dual=worst, minimax_failures=int((~fr.minimax_success).sum()),
                max_kkt_alpha_R=float(solved.kkt_stationarity.max()),
                min_E_alpha_R=float(solved[[f"E_{m}" for m in W.METRICS]].min().min()),
                dC_amb_rel_range=[float(solved.dC_amb_rel.min()), float(solved.dC_amb_rel.max())],
                frontier_monotone=bool(all((g.sort_values("k").shortfall.diff().dropna() <= 1e-9).all()
                                           for _, g in fr.groupby(["ch4", "horizon_yr", "caps"]))),
                seconds=time.time() - t0)
    W.write_json(W.OUT / "robust_meta.json", meta)
    nf = solved[solved.ch4 == "non_fossil"]
    print(nf[["horizon_yr", "caps", "min_C_star_bn_usd", "argmin_metric", "C_R_bn_usd", "dC_amb_rel", "binding"]]
          .round(3).to_string(index=False))
    print(rob[(rob.ch4 == "non_fossil") & (rob.caps == "capped")][["horizon_yr", "simultaneous_coverage"]].round(3).to_string(index=False))
    print(f"  frontier: max |minimax - dual| {worst:.1e}, minimax failures {meta['minimax_failures']}, "
          f"monotone {meta['frontier_monotone']}")
    print("robust done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
