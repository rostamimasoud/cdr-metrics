"""WP4 summary: headline numbers for the README (results/summary.json).

Main case: co-temporal deployment, scaled caps, non-fossil methane, AR5 and AR6 GWP100.
Agriculture is reported as min-max over the nine SSPs.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import wp4 as W

COLS = ["E_CT", "cost_ratio", "residual_warming_ratio", "store_factor", "target_factor"]


def rng(s):
    s = pd.Series(s).dropna()
    return [float(s.min()), float(s.max())] if len(s) else None


def main() -> int:
    irf = pd.read_csv(W.OUT / "irf_optimum.csv")
    rule = pd.read_csv(W.OUT / "rule_portfolios.csv")
    tg = pd.read_csv(W.OUT / "target_compare.csv")
    gas = pd.read_csv(W.OUT / "gas_factor_error.csv")
    out = {"k": W.read_json(W.K_CONFIRMED)["k"], "checks_pass": W.read_json(W.OUT / "checks.json")["all_pass"]}

    def by(df, extra, cols, **sel):
        d = df
        for k_, v in sel.items():
            d = d[d[k_] == v]
        res = {}
        for key, g in d.groupby(extra):
            key = key if isinstance(key, tuple) else (key,)
            res["/".join(f"{x:g}" if isinstance(x, float) else str(x) for x in key)] = {
                c: rng(g[c]) for c in cols}
        return res

    main_sel = dict(deploy="cotemporal", ch4="non_fossil")
    out["rule_capped"] = by(rule[rule.feasible], ["sector", "rule", "gwp", "horizon_yr"], COLS, caps="capped", **main_sel)
    out["rule_uncapped"] = by(rule, ["sector", "rule", "gwp", "horizon_yr"], COLS, caps="uncapped", **main_sel)
    out["rule_t0_uncapped"] = by(rule, ["sector", "rule", "gwp", "horizon_yr"], COLS, caps="uncapped",
                                 deploy="t0", ch4="non_fossil")
    out["irf_capped"] = by(irf[irf.feasible], ["sector", "schedule_gwp", "horizon_yr"],
                           ["coverage_CT", "cost_bn_usd", "rms_dT_net_mK", "peak_abs_dT_net_mK"], caps="capped", **main_sel)
    cap = rule[(rule.caps == "capped") & (rule.deploy == "cotemporal")]
    out["capped_rule_unattainable"] = {
        "/".join(map(str, k_)): f"{int((~g.feasible).sum())}/{len(g)}"
        for k_, g in cap.groupby(["sector", "ch4", "rule", "gwp", "horizon_yr"]) if (~g.feasible).any()}
    ci = irf[(irf.caps == "capped") & (irf.deploy == "cotemporal")]
    out["capped_irf_unattainable"] = {
        "/".join(map(str, k_)): f"{int((~g.feasible).sum())}/{len(g)}"
        for k_, g in ci.groupby(["sector", "ch4", "schedule_gwp", "horizon_yr"]) if (~g.feasible).any()}
    t = tg[tg.ch4 == "non_fossil"]
    out["t0_target_split"] = {f"{s}/{h:g}": dict(timing=rng(g.timing_factor), gas_metric_AR5=rng(g.gas_metric_factor_AR5),
                                                 target_t0_AR5=rng(g.target_factor_t0_AR5),
                                                 target_cotemporal_AR5=rng(g.target_factor_cotemporal_AR5))
                              for (s, h), g in t.groupby(["sector", "horizon_yr"])}
    gs = gas[gas.ch4 == "non_fossil"]
    out["weighted_abs_eps_GWP"] = {f"{s}/{h:g}": rng(g.weighted_abs_eps_GWP) for (s, h), g in gs.groupby(["sector", "horizon_yr"])}
    # methane convention: agricultural E_CT, gas-only minus non-fossil, same scenario/rule/TH
    a = rule[(rule.sector == "agriculture") & (rule.caps == "uncapped") & (rule.deploy == "cotemporal")]
    piv = a.pivot_table(index=["scenario", "rule", "gwp", "horizon_yr"], columns="ch4", values="E_CT")
    out["gas_only_minus_non_fossil_E_CT"] = rng(piv.gas_only - piv.non_fossil)
    out["h3"] = W.read_json(W.OUT / "h3_summary.json")["verdicts"]
    W.write_json(W.OUT / "summary.json", out)
    for k_ in ("k", "checks_pass", "gas_only_minus_non_fossil_E_CT"):
        print(f"  {k_}: {out[k_]}")
    print("summary done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
