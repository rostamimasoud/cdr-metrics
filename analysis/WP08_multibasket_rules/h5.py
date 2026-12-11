"""WP8 step 6: joint allocation against sequential single-basket optima.

Sequential: the baskets are solved one after the other in both orders (short first, long first);
the later basket only adds deployment within the capacity left, and every cost is charged on
totals, so the later basket minimises its cost increment (wp8.Case.solve_sequential).
Margin = C_sequential / C_joint - 1 (>= 0 because the sequential result is feasible for the joint
problem). Factors of the comparison:
  * cost curvature gamma in wp8.GAMMAS (baseline 1.6; others);
  * dispersion of the relative credit b_{i,k1}/b_{i,k2} across measures: standard deviation of
    ln(b_i1/b_i2) over the measures usable in both baskets with positive credit in both
    (wp8.relative_credit_dispersion; no definition exists for the statistic, this is the plain
    scale-free reading of "dispersion"; it is zero exactly when the credits are proportional,
    i.e. a common metric up to scale, where Prop. 2 gives a zero margin).
Configurations: the four two-basket rules (wp8.TWO_BASKET_RULES) and the nine per-gas metric pairs
at every TH, with and without caps. On the diagonal (common metric) the joint optimum equals the
aggregate one (Prop. 2, checked in per_gas.py), but the sequential margin need not vanish: methane
removal is admissible only in the CH4 basket, so a CH4-first solve fixes its level
without knowing what the N2O basket will cost. The diagonal therefore isolates the part of the
margin that comes from admissibility, not from credit dispersion (dispersion is 0 there).

Outputs (results/): h5.csv, h5_meta.json.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

import wp8 as W


def configs(C: W.Case):
    for rule in W.TWO_BASKET_RULES:
        yield dict(family="two_basket", rule=rule, horizon_yr=W.TH_L), W.rule_baskets(C, rule)
    for h in W.HORIZONS:
        for m1 in W.METRICS:
            for m2 in W.METRICS:
                yield dict(family="per_gas", rule=f"{m1}/{m2}", horizon_yr=h), W.per_gas(m1, m2, h)


def main() -> int:
    t0 = time.time()
    rows = []
    worst_kkt = 0.0
    for capped in (True, False):
        for g in W.GAMMAS:
            C = W.case(gamma=g, capped=capped)
            for meta, bks in configs(C):
                row = dict(caps="capped" if capped else "uncapped", gamma=g, **meta,
                           baskets=" + ".join(b.label for b in bks))
                disp, excl = W.relative_credit_dispersion(C, bks)
                row.update(dispersion_ln_sd=disp, n_one_basket_only=excl)
                sol = C.solve_joint(bks)
                if sol is None:
                    row.update(joint_feasible=False)
                    rows.append(row)
                    continue
                worst_kkt = max(worst_kkt, float(sol.kkt["stationarity"]))
                row.update(joint_feasible=True, cost_joint_bn_usd=sol.cost / 1e9)
                for tag, order in (("short_first", (0, 1)), ("long_first", (1, 0))):
                    sq = C.solve_sequential(bks, order)
                    row[f"{tag}_feasible"] = sq["feasible"]
                    row[f"{tag}_cost_bn_usd"] = sq["cost"] / 1e9
                    row[f"{tag}_margin"] = sq["cost"] / sol.cost - 1.0 if sq["feasible"] else float("inf")
                    if not sq["feasible"]:
                        row[f"{tag}_failed_basket"] = sq["failed_basket"]
                        row[f"{tag}_coverage_failed"] = sq["coverage_failed"]
                rows.append(row)
            print(f"  {'capped' if capped else 'uncapped':8s} gamma {g:.1f} done ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(W.OUT / "h5.csv", index=False)
    ok = df[df.joint_feasible == True]  # noqa: E712
    diag = ok[(ok.family == "per_gas") & (ok.rule.str.split("/").str[0] == ok.rule.str.split("/").str[1])]
    fin = [c for c in ("short_first_margin", "long_first_margin")]
    neg = float(np.nanmin(ok[fin].replace(np.inf, np.nan).values))
    meta = dict(max_kkt=worst_kkt, min_margin=neg,
                diagonal_max_abs_margin=float(np.nanmax(np.abs(diag[fin].replace(np.inf, np.nan).values))),
                seconds=time.time() - t0)
    W.write_json(W.OUT / "h5_meta.json", meta)
    show = ok[ok.family == "two_basket"].pivot_table(index=["caps", "rule"], columns="gamma",
                                                     values=["short_first_margin", "long_first_margin"])
    print(show.round(4).to_string())
    print(pd.Series(meta).to_string())
    print("h5 done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
