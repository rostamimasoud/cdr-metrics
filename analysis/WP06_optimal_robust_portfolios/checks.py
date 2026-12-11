"""WP6 checks (results/checks.json). Each check is a number with a pass rule.

 1 d1b        CT 100 yr, capped: 1.270 (non-fossil) and 1.325 (gas-only) trillion USD
 2 optima     solver = closed form (cost 1e-9, alpha 1e-4), KKT stationarity <= rpwork KKT_TOL
 3 coverage   unattainable capped cells are exactly those with coverage < 1 (WP5 table 1)
 4 diagonal   E_{m|m} = 1 and R_{m|m} = 0; every finite R >= 0
 5 robust     alpha_R meets all three metrics; C(alpha_R) >= max_m C*_m; dC_amb >= 0
 6 frontier   shortfall decreasing in K; 0 at the top where alpha_R exists, else 1 - coverage;
              minimax (eq. 18) agrees with the dual form where it converges
 7 series     CT optimum: integral of dT_net over [0, TH] = 0; dT optimum: dT_net(TH) = 0
 8 remark     uncapped: gas-only counterfactual leaves the CT composition unchanged
 9 benchmark  permanent-only deployment for CT 100 yr = 20.4 Gt (WP5)
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import wp6 as W
from rpwork import solvers as S


def main() -> int:
    opt = pd.read_csv(W.OUT / "optima.csv")
    mat = pd.read_csv(W.OUT / "matrices.csv")
    rob = pd.read_csv(W.OUT / "robust.csv")
    fr = pd.read_csv(W.OUT / "frontier.csv")
    ser = pd.read_csv(W.OUT / "series.csv.gz")
    ben = pd.read_csv(W.OUT / "benchmarks.csv")
    om, mm, rm, xm = (W.read_json(W.OUT / f) for f in
                      ("optima_meta.json", "matrices_meta.json", "robust_meta.json", "remark_test.json"))
    out, ok = {}, True
    sel = opt[(opt.metric == "CT") & (opt.horizon_yr == 100) & (opt.caps == "capped")].set_index("ch4")
    out["d1b_trillion"] = {c: float(sel.loc[c, "cost_bn_usd"] / 1e3) for c in W.CH4_CASES}
    ok &= round(out["d1b_trillion"]["non_fossil"], 3) == 1.270 and round(out["d1b_trillion"]["gas_only"], 3) == 1.325
    out["optima"] = dict(max_kkt=om["max_kkt"], alpha=om["max_alpha_diff"], cost=om["max_cost_diff"])
    ok &= om["max_kkt"] <= S.KKT_TOL and om["max_alpha_diff"] <= W.ALPHA_RTOL and om["max_cost_diff"] <= W.COST_RTOL
    cap = opt[opt.caps == "capped"]
    out["coverage_consistent"] = bool(((cap.coverage >= 1) == cap.attainable).all())
    ok &= out["coverage_consistent"]
    out["diagonal"] = dict(E=mm["diag_E_minus_1_max"], R=mm["diag_R_max_rel"], min_R_rel=mm["min_R_rel"])
    ok &= mm["diag_E_minus_1_max"] < 1e-12 and mm["diag_R_max_rel"] < 1e-9 and mm["min_R_rel"] > -1e-9
    sv = rob[rob.alpha_R_solved]
    out["robust"] = dict(min_E=rm["min_E_alpha_R"], max_kkt=rm["max_kkt_alpha_R"],
                         cost_vs_max_cstar=float((sv.C_R_bn_usd / sv.max_C_star_bn_usd).min()),
                         dC_amb_rel=rm["dC_amb_rel_range"])
    ok &= rm["min_E_alpha_R"] >= 1 - 1e-7 and rm["max_kkt_alpha_R"] <= S.KKT_TOL \
        and out["robust"]["cost_vs_max_cstar"] >= 1 - 1e-9 and rm["dC_amb_rel_range"][0] >= 0
    tops = fr.sort_values("k").groupby(["ch4", "horizon_yr", "caps"]).tail(1).merge(
        rob[["ch4", "horizon_yr", "caps", "alpha_R_exists", "simultaneous_coverage"]], on=["ch4", "horizon_yr", "caps"])
    want = np.where(tops.alpha_R_exists, 0.0, 1.0 - tops.simultaneous_coverage)
    out["frontier"] = dict(monotone=rm["frontier_monotone"], top_max_abs=float(np.max(np.abs(tops.shortfall - want))),
                           minimax_vs_dual=rm["max_frontier_minimax_vs_dual"], minimax_failures=rm["minimax_failures"])
    ok &= rm["frontier_monotone"] and out["frontier"]["top_max_abs"] < 1e-6 and rm["max_frontier_minimax_vs_dual"] < 1e-6
    th = ser[ser.t_yr == ser.horizon_yr]
    ct = th[th.metric == "CT"].merge(opt[opt.metric == "CT"][["ch4", "horizon_yr", "caps", "B_E"]],
                                      on=["ch4", "horizon_yr", "caps"])
    out["series_CT_cum_over_BE"] = float((ct.cum_dT_net_K_yr / ct.B_E).abs().max())
    dt = th[th.metric == "dT"].merge(opt[opt.metric == "dT"][["ch4", "horizon_yr", "caps", "B_E"]],
                                      on=["ch4", "horizon_yr", "caps"])
    out["series_dT_end_over_BE"] = float((dt.dT_net_K / dt.B_E).abs().max())
    ok &= out["series_CT_cum_over_BE"] < 1e-9 and out["series_dT_end_over_BE"] < 1e-9
    out["remark_uncapped_gas_only_tv"] = xm["uncapped_max_tv_gas_only"]
    ok &= xm["uncapped_max_tv_gas_only"] < 1e-12
    b = ben[(ben.ch4 == "non_fossil") & (ben.metric == "CT") & (ben.horizon_yr == 100) & (ben.benchmark == "permanent_only")]
    out["permanent_only_CT100_Gt"] = float(b.deployment_Mt.iloc[0] / 1e3)
    ok &= round(out["permanent_only_CT100_Gt"], 1) == 20.4
    out["all_pass"] = bool(ok)
    W.write_json(W.OUT / "checks.json", out)
    for k, v in out.items():
        print(f"  {k}: {v}")
    print("checks done" if ok else "checks FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
