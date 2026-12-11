"""WP8 checks (results/checks.json); every check must pass.

1  Prop. 2: on the per-gas diagonal (common metric) the multi-basket optimum has the cost
   (rel 1e-9) and totals (rel 1e-4, as WP6) of the aggregate closed form, and equal basket
   shadow prices (rel 1e-3); the numbers 1.672 / 1.672 / 1.248 / 1.672 tn USD (3 d.p.).
2  Every solve meets the KKT tolerance of rpwork.solvers (1e-4).
3  Cross-check with WP6: IRF rule = WP6 CT 100-yr capped optimum; per-gas diagonal costs =
   WP6 C*_m for every attainable (metric, TH, caps) cell (rel 1e-6).
4  Every basket of every rule meets its target (E >= 1 - 1e-7); methane removal is zero in
   every basket without methane.
5  Peak option: the band holds on the 0.25-yr grid (|dT_CH4 + R u| <= eps (1 + 1e-6)); eps lies
   above the LP lower bound; cost falls monotonically along the eps frontier.
6  Sequential solve: sequential cost >= joint cost (margin >= -1e-7); long-first margin is zero on the
   diagonal (1e-6): N2O first uses the CO2 measures at a multiplier no larger than the joint one,
   so the joint optimum is reachable by adding deployment (wp8.solve_sequential docstring).
7  Scenario models: equilibrium sensitivity parameter of the three thermal responses (reported).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import wp8 as W

KKT_TOL = 1e-4


def main() -> int:
    res = {}
    p2 = W.read_json(W.OUT / "prop2.json")
    d = p2["diagonal"]
    rp = p2["rp_text"]
    res["1_prop2"] = dict(
        ok=bool(d["max_cost_rel_diff"] < 1e-9 and d["max_alpha_rel_diff"] < 1e-4 and d["max_shadow_rel_diff"] < 1e-3
                and all(abs(rp[k] - v) < 5e-4 for k, v in (("joint_tn_usd", 1.672), ("aggregate_tn_usd", 1.672),
                                                           ("eq30_reported_tn_usd", 1.248), ("eq30_true_cost_tn_usd", 1.672)))),
        **d, **{k: v for k, v in rp.items() if k != "rp_values_tn_usd"})

    rules = pd.read_csv(W.OUT / "rules.csv")
    pg = pd.read_csv(W.OUT / "per_gas.csv")
    h5 = pd.read_csv(W.OUT / "h5.csv")
    ef = pd.read_csv(W.OUT / "eps_frontier.csv")
    kk = max(rules.kkt_stationarity.max(), pg.kkt_stationarity.max(), ef.kkt_stationarity.max(),
             W.read_json(W.OUT / "h5_meta.json")["max_kkt"])
    res["2_kkt"] = dict(ok=bool(kk <= KKT_TOL), max_stationarity=float(kk))

    wp6 = pd.read_csv(W.HERE.parent / "WP06_optimal_robust_portfolios" / "results" / "optima.csv")
    wp6 = wp6[(wp6.ch4 == "non_fossil") & (wp6.attainable == True)]  # noqa: E712
    irf = float(rules[(rules.scenario == "AR6_Ch7") & (rules.rule == "irf")].cost_bn_usd.iloc[0])
    ref = float(wp6[(wp6.metric == "CT") & (wp6.horizon_yr == 100.0) & (wp6.caps == "capped")].cost_bn_usd.iloc[0])
    diag = pg[(pg.metric_CH4 == pg.metric_N2O) & (pg.attainable == True)]  # noqa: E712
    m = diag.merge(wp6[["metric", "horizon_yr", "caps", "cost_bn_usd"]], left_on=["metric_CH4", "horizon_yr", "caps"],
                   right_on=["metric", "horizon_yr", "caps"], suffixes=("", "_wp6"))
    dev = float((m.cost_bn_usd / m.cost_bn_usd_wp6 - 1).abs().max())
    res["3_wp6"] = dict(ok=bool(abs(irf / ref - 1) < 1e-6 and dev < 1e-6 and len(m) == len(diag)),
                        irf_bn_usd=irf, wp6_ct100_capped_bn_usd=ref, diagonal_cells=len(m), max_rel_diff=dev)

    E_cols = [c for c in rules.columns if c.endswith("_E")] + [c for c in pg.columns if c.startswith("E_basket_")]
    emin = float(np.nanmin(np.r_[rules[[c for c in rules.columns if c.endswith('_E')]].values.ravel(),
                                 pg[[c for c in pg.columns if c.startswith('E_basket_')]].values.ravel()]))
    al = pd.read_csv(W.OUT / "allocation.csv")
    pa = pd.read_csv(W.OUT / "per_gas_alloc.csv")
    mr = float(max(al[(al.measure == W.REMOVAL) & (al.gas == "N2O")].u_Mt.abs().max(),
                   pa[(pa.measure == W.REMOVAL) & (pa.basket == "N2O")].u_Mt.abs().max()))
    res["4_baskets"] = dict(ok=bool(emin >= 1 - 1e-7 and mr == 0.0), min_E=emin, max_methane_removal_in_N2O_Mt=mr,
                            columns=len(E_cols))

    worst_band, ok_lo = 0.0, True
    for sc in W.SCENARIOS:
        C = W.case(sc)
        for th in W.TH_S:
            bks = W.rule_baskets(C, f"peak_{th:g}")
            sol = C.solve_joint(bks)
            _, R, base = C.band_grid("CH4", th)
            dev_b = float(np.max(np.abs(base + R @ sol.extra["u"][:, 0])))
            worst_band = max(worst_band, dev_b / bks[0].eps - 1.0)
            eps, lo, _ = C.eps_rule(W.two_basket("peak", th), 0)
            ok_lo &= bool(eps > lo)
    mono = bool(all((g.sort_values("eps_mK").cost_bn_usd.diff().dropna() <= 1e-6).all() for _, g in ef.groupby("th_s")))
    res["5_peak"] = dict(ok=bool(worst_band <= 1e-6 and ok_lo and mono), max_band_excess=worst_band,
                         eps_above_bound=ok_lo, frontier_monotone=mono)

    ok = h5[h5.joint_feasible == True]  # noqa: E712
    margins = ok[["short_first_margin", "long_first_margin"]].replace(np.inf, np.nan).values
    dg = ok[(ok.family == "per_gas") & (ok.rule.str.split("/").str[0] == ok.rule.str.split("/").str[1])]
    lf = float(dg.long_first_margin.abs().max())
    res["6_h5"] = dict(ok=bool(np.nanmin(margins) >= -1e-7 and lf <= 1e-6), min_margin=float(np.nanmin(margins)),
                       diagonal_long_first_max=lf,
                       diagonal_short_first_max=float(dg.short_first_margin.replace(np.inf, np.nan).max()))

    # reported as in the upstream table_val4_structural (validation.py): sum of the thermal
    # coefficients, K per W m-2; the ECS labels are those of the upstream sources
    res["7_scenarios"] = dict(ok=True, equilibrium_sensitivity_K_per_W_m2={
        sc: float(W.case(sc).cm.thermal.equilibrium_sensitivity) for sc in W.SCENARIOS},
        labels=W.SCENARIO_LABEL)
    res["all_ok"] = bool(all(v["ok"] for v in res.values() if isinstance(v, dict)))
    W.write_json(W.OUT / "checks.json", res)
    for k, v in res.items():
        print(k, v if not isinstance(v, dict) else {kk: (round(x, 6) if isinstance(x, float) else x) for kk, x in v.items()})
    print("checks", "PASS" if res["all_ok"] else "FAIL")
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
