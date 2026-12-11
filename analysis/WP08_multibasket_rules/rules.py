"""WP8 steps 2, 4 and 5: the two-basket rule against the single-basket and IRF rules, in three
climate scenarios (comparison rules, scenario analysis, validation tier 5).

For each thermal scenario (wp8.SCENARIOS) and rule (wp8.RULES), with caps, gamma = 1.6:
  * least-cost portfolio of the rule (wp8.Case.solve_joint, KKT-checked);
  * IRF evaluation over [0, T_H,L]: cost, CT coverage, residual warming, peak |dT_net|, maximum
    overshoot, near-term peaks on [0, 20] and [0, 30] (wp8.Case.evaluate);
  * allocation u_{i,k} to the baskets and the shadow price of each metric basket (Lagrange
    multiplier of its row), also times the basket target (cost of a 100 % target change
    at the margin); for the peak option the shadow price of the tolerance dC/d eps, by central
    difference (eps +- 1 %), and the eps of the rule (wp8.Case.eps_rule).
Peak-option frontier (AR6 Ch. 7 only): eps from the least attainable value + 2 % of
the range to the no-action peak, wp8.N_EPS points, each solved and evaluated as above.
Series: dT_net(t) of every rule and of no action, 0-150 yr, 0.5-yr step.

Outputs (results/): rules.csv, allocation.csv, eps_frontier.csv, series.csv.gz, rules_meta.json.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

import wp8 as W

SERIES_T = np.arange(0.0, 150.0 + 1e-9, 0.5)
EPS_STEP = 0.01


def solve_rule(C: W.Case, rule: str):
    bks = W.rule_baskets(C, rule)
    sol = C.solve_joint(bks)
    if sol is None:
        raise RuntimeError(f"{C.scenario} {rule}: infeasible within caps")
    return bks, sol


def main() -> int:
    t0 = time.time()
    rows, alloc, series, front = [], [], [], []
    worst_kkt = 0.0
    for sc in W.SCENARIOS:
        C = W.case(sc)
        na = C.no_action()
        rows.append(dict(scenario=sc, rule="no_action", **na))
        series.append(pd.DataFrame(dict(scenario=sc, rule="no_action", t_yr=SERIES_T,
                                        dT_net_mK=1e3 * C.dte.eval(SERIES_T))))
        for rule in W.RULES:
            bks, sol = solve_rule(C, rule)
            worst_kkt = max(worst_kkt, float(sol.kkt["stationarity"]))
            ev = C.evaluate(sol.alpha)
            row = dict(scenario=sc, rule=rule, baskets=" + ".join(b.label for b in bks), **ev,
                       kkt_stationarity=float(sol.kkt["stationarity"]))
            tags = sol.extra["tags"]
            for k, bk in enumerate(bks):
                if bk.kind in ("metric", "co2e"):
                    _, c = C.basket_rows(bk)
                    # a band basket has many rows, so the basket's row is found by its tag
                    lam = float(sol.multipliers[int(np.flatnonzero(tags == k)[0])])
                    row[f"basket{k}_target"] = float(c[0])
                    row[f"basket{k}_E"] = C.basket_value(bk, sol.extra["u"][:, k])
                    row[f"basket{k}_shadow_usd_per_unit"] = lam
                    row[f"basket{k}_shadow_x_target_bn_usd"] = lam * float(c[0]) / 1e9
                else:
                    eps, lo, hi = C.eps_rule(W.two_basket("peak", bk.horizon), 0)
                    up = C.solve_joint([bk.with_eps(eps * (1 + EPS_STEP))] + bks[1:])
                    dn = C.solve_joint([bk.with_eps(eps * (1 - EPS_STEP))] + bks[1:])
                    row.update({f"basket{k}_eps_mK": 1e3 * eps, f"basket{k}_eps_min_mK": 1e3 * lo,
                                f"basket{k}_eps_free_mK": 1e3 * hi,
                                f"basket{k}_shadow_bn_usd_per_mK": (up.cost - dn.cost) / (2 * EPS_STEP * eps) / 1e9 / 1e3})
            rows.append(row)
            for i, n in enumerate(C.names):
                for k, bk in enumerate(bks):
                    alloc.append(dict(scenario=sc, rule=rule, measure=n, basket=bk.label, basket_index=k,
                                      gas=bk.gas, u_Mt=sol.extra["u"][i, k] / 1e9,
                                      cap_Mt=C.caps[i] / 1e9))
            net = C.dte.eval(SERIES_T)
            for a, r in zip(sol.alpha, C.responses):
                net = net + a * r.eval(SERIES_T)
            series.append(pd.DataFrame(dict(scenario=sc, rule=rule, t_yr=SERIES_T, dT_net_mK=1e3 * net)))
            print(f"  {sc:8s} {rule:8s} cost {ev['cost_bn_usd']:8.1f} peak {ev['peak_abs_mK']:6.2f} "
                  f"resid {ev['residual_warming_share']:.3f} ({time.time() - t0:.0f} s)", flush=True)
    # eps frontier of the peak option, AR6 Ch. 7
    C = W.case("AR6_Ch7")
    for th in W.TH_S:
        bks = W.two_basket("peak", th)
        eps0, lo, hi = C.eps_rule(bks, 0)
        for j, eps in enumerate(np.linspace(eps0, hi, W.N_EPS)):
            sol = C.solve_joint([bks[0].with_eps(eps), bks[1]])
            worst_kkt = max(worst_kkt, float(sol.kkt["stationarity"]))
            front.append(dict(th_s=th, j=j, eps_mK=1e3 * eps, eps_min_mK=1e3 * lo, eps_free_mK=1e3 * hi,
                              **C.evaluate(sol.alpha), kkt_stationarity=float(sol.kkt["stationarity"])))
    df = pd.DataFrame(rows)
    df.to_csv(W.OUT / "rules.csv", index=False)
    pd.DataFrame(alloc).to_csv(W.OUT / "allocation.csv", index=False)
    pd.DataFrame(front).to_csv(W.OUT / "eps_frontier.csv", index=False)
    pd.concat(series).to_csv(W.OUT / "series.csv.gz", index=False)
    W.write_json(W.OUT / "rules_meta.json", dict(max_kkt=worst_kkt, gwp_set=W.GWP_SET, th_l=W.TH_L,
                                                 th_s=W.TH_S, peak_margin=W.PEAK_MARGIN,
                                                 seconds=time.time() - t0))
    cols = ["cost_bn_usd", "E_CT100_all", "residual_warming_share", "peak_abs_mK", "max_overshoot_mK",
            "peak_abs_0_20_mK", "peak_abs_0_30_mK"]
    print(df.set_index(["scenario", "rule"])[cols].round(3).to_string())
    print(f"  max KKT {worst_kkt:.1e}")
    print("rules done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
