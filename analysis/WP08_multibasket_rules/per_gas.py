"""WP8 steps 1 and 3: the common-metric reduction and one basket per gas under
gas-specific metrics (one basket per gas under gas-specific metrics).

Grid: CH4 basket under metric m1, N2O basket under metric m2, both at the same TH, m1, m2 in
(CRF, dT, CT), TH in wp8.HORIZONS, with and without caps (where the capped problem is not
attainable, report the largest attainable fraction and the uncapped portfolio), gamma = 1.6.
For each cell: attainability (coverage, LP), least cost (eq. 28), totals and allocation
u_{i,k}, basket shadow prices, and E_m of the whole pathway under each metric at TH.

Prop. 2 (diagonal m1 = m2): the per-gas problem must have the cost and totals of the aggregate
problem with target B^CH4 + B^N2O, solved here in closed form (wp8.closed_form), and equal basket
shadow prices. Reference check (independent earlier check): CT at 100 yr, the
five CO2-based measures (methane removal excluded), caps: joint = aggregate = USD 1.672 tn; the
cost term sum_i sum_g C_i(u_ig) of the separate-costing formulation reports USD 1.248 tn for a
deployment whose cost on totals is USD 1.672 tn.

Outputs (results/): per_gas.csv, per_gas_alloc.csv, prop2.json.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

import wp8 as W
from rpwork import solvers as S  # noqa: F401


def split_cost_problem(C: W.Case, baskets):
    """Separate costing: each gas share of a measure charged separately, caps on totals."""
    A, c, G, up, _ = C.rows(baskets)
    K = len(baskets)
    dup = [m for m in C.measures for _ in range(K)]          # u row-major: i * K + k
    sol = W.solve_convex(dup, A, c, upper=up)
    u = sol.v.reshape(C.N, K)
    return sol.cost, C.cost(u.sum(axis=1)), u


def main() -> int:
    t0 = time.time()
    rows, alloc, diag = [], [], []
    worst_kkt = 0.0
    for capped in (True, False):
        C = W.case(capped=capped)
        for h in W.HORIZONS:
            for m1 in W.METRICS:
                for m2 in W.METRICS:
                    bks = W.per_gas(m1, m2, h)
                    cov = C.coverage(bks) if capped else float("inf")
                    row = dict(caps="capped" if capped else "uncapped", horizon_yr=h, metric_CH4=m1,
                               metric_N2O=m2, B_CH4=C.target("CH4", m1, h), B_N2O=C.target("N2O", m2, h),
                               coverage=cov, attainable=bool(cov >= 1.0 - 1e-9))
                    if not row["attainable"]:
                        rows.append(row)
                        continue
                    sol = C.solve_joint(bks)
                    worst_kkt = max(worst_kkt, float(sol.kkt["stationarity"]))
                    u = sol.extra["u"]
                    row.update(cost_bn_usd=sol.cost / 1e9, kkt_stationarity=float(sol.kkt["stationarity"]))
                    for k, (g, bk) in enumerate(zip(W.GASES, bks)):
                        lam = float(sol.multipliers[int(np.flatnonzero(sol.extra["tags"] == k)[0])])
                        row[f"E_basket_{g}"] = C.basket_value(bk, u[:, k])
                        row[f"shadow_{g}_usd_per_unit"] = lam
                        row[f"shadow_{g}_x_target_bn_usd"] = lam * row[f"B_{g}"] / 1e9
                    for m in W.METRICS:
                        row[f"E_{m}_all"] = float(C.credit(m, h) @ sol.alpha) / C.target("all", m, h)
                    for i, n in enumerate(C.names):
                        row[f"alpha_{n}_Mt"] = sol.alpha[i] / 1e9
                        for k, g in enumerate(W.GASES):
                            alloc.append(dict(caps=row["caps"], horizon_yr=h, metric_CH4=m1, metric_N2O=m2,
                                              measure=n, basket=g, u_Mt=u[i, k] / 1e9))
                    if m1 == m2:
                        b, B = C.credit(m1, h), C.target("all", m1, h)
                        a = W.closed_form(C.measures, b, B, C.caps)
                        ca = C.cost(a)
                        pos = a > 0
                        d = dict(caps=row["caps"], horizon_yr=h, metric=m1, cost_per_gas_bn_usd=sol.cost / 1e9,
                                 cost_aggregate_bn_usd=ca / 1e9, cost_rel_diff=sol.cost / ca - 1.0,
                                 alpha_max_rel_diff=float(np.max(np.abs(sol.alpha[pos] - a[pos]) / a[pos])),
                                 alpha_stray_Mt=float(np.max(np.abs(sol.alpha[~pos]))) / 1e9 if np.any(~pos) else 0.0,
                                 shadow_rel_diff=abs(row["shadow_CH4_usd_per_unit"] / row["shadow_N2O_usd_per_unit"] - 1.0))
                        diag.append(d)
                    rows.append(row)
            print(f"  {'capped' if capped else 'uncapped':8s} TH {h:5.0f} done ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(W.OUT / "per_gas.csv", index=False)
    pd.DataFrame(alloc).to_csv(W.OUT / "per_gas_alloc.csv", index=False)
    dg = pd.DataFrame(diag)
    # reference-check numbers (five CO2-based measures, CT 100 yr, caps)
    C5 = W.case(drop=(W.REMOVAL,))
    bks = W.per_gas("CT", "CT", 100.0)
    joint = C5.solve_joint(bks)
    agg = W.closed_form(C5.measures, C5.credit("CT", 100.0), C5.target("all", "CT", 100.0), C5.caps)
    split_reported, split_true, _ = split_cost_problem(C5, bks)
    out = dict(
        diagonal=dict(cells=len(dg), max_cost_rel_diff=float(dg.cost_rel_diff.abs().max()),
                      max_alpha_rel_diff=float(dg.alpha_max_rel_diff.max()),
                      max_alpha_stray_Mt=float(dg.alpha_stray_Mt.max()),
                      max_shadow_rel_diff=float(dg.shadow_rel_diff.max())),
        rp_text=dict(joint_tn_usd=joint.cost / 1e12, aggregate_tn_usd=C5.cost(agg) / 1e12,
                     eq30_reported_tn_usd=split_reported / 1e12, eq30_true_cost_tn_usd=split_true / 1e12,
                     rp_values_tn_usd=dict(joint=1.672, aggregate=1.672, eq30_reported=1.248, eq30_true=1.672)),
        max_kkt=worst_kkt, seconds=time.time() - t0)
    dg.to_csv(W.OUT / "prop2_diagonal.csv", index=False)
    W.write_json(W.OUT / "prop2.json", out)
    print(pd.Series(out["diagonal"]).to_string())
    print(pd.Series(out["rp_text"]).to_string())
    piv = df[df.caps == "capped"].pivot_table(index=["horizon_yr", "metric_CH4"], columns="metric_N2O",
                                              values="cost_bn_usd")
    print(piv.round(0).to_string())
    print(f"  max KKT {worst_kkt:.1e}")
    print("per_gas done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
