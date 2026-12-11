"""WP12 checks (written to results/checks.json). Every check must pass; a failure exits with code 1.

  1. section 6 table = WP6 optima (capped where attainable, else uncapped); costs recomputed in
     closed form agree with WP6 to 1e-9
  2. portfolio credits: sum_i alpha_i / D_{i,m} = B_E,m / Psi_m for every reported portfolio (1e-9);
     for CT the storage ratio is exactly 1
  3. unit translations: Theorem 1 (alpha = iGTP D_i, 1e-12), Corollary 1 (gas error the same for
     every measure, 1e-12), translated / alpha - 1 = total error
  4. traditional-metric error: B_E,CT splits exactly into the CH4 and N2O parts; the weighted
     GWP error equals the WP4 formula applied to the same pathway (recomputed)
  5. robustness central case = WP6 costs (capped and uncapped, 1e-9), WP6 alpha_R costs (1e-6),
     WP7 no-regret sets and sign sets (exact)
  6. robustness: alpha_R KKT stationarity <= 1e-4; every perturbed setting differs from central
  7. validation (tier 6): AR5 model within the tier-1 limits of AR5 Table 8.A.1 / 8.7
     (2 % GWP, 5 % GTP); AR6 model GWP100 within 2 % of AR6 Table 7.15
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import wp12 as W
import summary as SU
from rpwork import translation as T


def main() -> int:
    res, ok = {}, True

    def put(name, passed, value):
        nonlocal ok
        res[name] = dict(passed=bool(passed), value=value)
        ok &= bool(passed)
        print(f"{'PASS' if passed else 'FAIL'}  {name}: {value}")

    # 1
    s6 = pd.read_csv(W.OUT / "section6_summary.csv")
    o = W.wp6_optima()
    worst = 0.0
    for _, r in s6.iterrows():
        q = o[(o.horizon_yr == r.horizon_yr) & (o.metric == r.metric) & (o.caps == r.reported)].iloc[0]
        ms = W.CASE.measures if r.reported == "capped" else W.M.without_caps(W.CASE.measures)
        caps = W.S.caps_of(ms)
        a = W.closed_form(ms, W.credits_of(q), float(q.B_E), caps)
        worst = max(worst, abs(W.cost(ms, a) / 1e9 / float(r.cost_bn_usd) - 1.0))
    expect_unc = {("dT", 75.0), ("dT", 100.0), ("dT", 120.0), ("dT", 150.0), ("CRF", 150.0)}
    got_unc = {(r.metric, float(r.horizon_yr)) for _, r in s6[s6.reported == "uncapped"].iterrows()}
    put("1_section6_closed_form_cost", worst < 1e-9, worst)
    put("1_uncapped_rows_as_WP5_table1", got_unc == expect_unc, sorted(got_unc))

    # 2
    pc = pd.read_csv(W.OUT / "portfolio_credits.csv")
    tot = pc[pc.measure == "total"]
    d = float(np.max(np.abs(tot.credit_Mt_CO2e / tot.target_Mt_CO2e - 1.0)))
    put("2_credits_sum_to_target", d < 1e-9, d)
    ct = tot[tot.metric == "CT"]
    put("2_CT_storage_ratio_one", float(np.max(np.abs(ct.storage_ratio - 1.0))) < 1e-12,
        float(np.max(np.abs(ct.storage_ratio - 1.0))))

    # 3
    tu = pd.read_csv(W.OUT / "translated_units.csv")
    c = tu[tu.metric == "CT"]
    f = float(np.max(np.abs(c.igtp * c.d_ct / c.compensation_ratio - 1.0)))
    put("3_theorem1_factorisation", f < 1e-12, f)
    sp = float(tu[tu.metric.isin(["GWP", "GTP"])].groupby(["gas_key", "horizon", "metric"]).gas_error
               .agg(lambda x: x.max() - x.min()).max())
    put("3_corollary1_gas_error_measure_independent", sp < 1e-12, sp)
    te = float(np.nanmax(np.abs(tu.translated / tu.compensation_ratio - 1.0 - tu.total_error)))
    put("3_total_error_consistent", te < 1e-12, te)

    # 4
    tr = pd.read_csv(W.OUT / "traditional_error.csv")
    put("4_target_split_by_gas", float(tr.sum_check.abs().max()) < 1e-12, float(tr.sum_check.abs().max()))
    re = SU.traditional_error(W.CASE.model, W.CASE.pathway)
    dd = float(np.max(np.abs(re.weighted_abs_eps_GWP.values - tr.weighted_abs_eps_GWP.values)))
    put("4_weighted_error_recomputed", dd < 1e-15, dd)

    # 5
    rb = pd.read_csv(W.OUT / "robustness.csv")
    nr = pd.read_csv(W.OUT / "noregret.csv")
    cen = rb[rb.setting == "central"]
    worst, miss = 0.0, []
    for _, r in cen.iterrows():
        for cv in ("capped", "uncapped"):
            q = o[(o.horizon_yr == r.horizon_yr) & (o.metric == r.metric) & (o.caps == cv)].iloc[0]
            mine = r.cost_capped_bn_usd if cv == "capped" else r.cost_uncapped_bn_usd
            if bool(q.attainable):
                worst = max(worst, abs(mine / q.cost_bn_usd - 1.0))
            elif not np.isnan(mine):
                miss.append((cv, r.metric, r.horizon_yr))
    put("5_central_costs_equal_WP6", worst < 1e-9 and not miss, dict(max_rel=worst, unexpected=miss))
    r6 = W.wp6_robust()
    nc = nr[nr.setting == "central"]
    worst = 0.0
    for _, r in nc[nc.alpha_R_solved].iterrows():
        q = r6[(r6.caps == r.caps) & (r6.horizon_yr == r.horizon_yr)].iloc[0]
        worst = max(worst, abs(r.C_R_bn_usd / q.C_R_bn_usd - 1.0))
    put("5_central_alpha_R_cost_equal_WP6", worst < 1e-6, worst)
    n7 = pd.read_csv(W.WP7 / "noregret.csv")
    n7 = n7[n7.ch4 == "non_fossil"]
    bad = []
    for _, r in nc.iterrows():
        q = n7[(n7.caps == r.caps) & (n7.horizon_yr == r.horizon_yr)].iloc[0]
        a = r.N if isinstance(r.N, str) else ""
        b = q.N if isinstance(q.N, str) else ""
        if a != b or r.sign_set != q.sign_set:
            bad.append((r.caps, r.horizon_yr, a, b))
    put("5_central_N_equal_WP7", not bad, bad)

    # 6
    meta = W.read_json(W.OUT / "robustness_meta.json")
    put("6_alpha_R_kkt", meta["max_kkt_alpha_R"] <= 1e-4, meta["max_kkt_alpha_R"])
    same = []
    for s, g in rb[rb.setting != "central"].groupby("setting"):
        if np.allclose(g.B_E.values, cen.B_E.values, rtol=1e-14, atol=0.0) and \
                np.allclose(g[[f"b_{n}" for n in W.NAMES]].values, cen[[f"b_{n}" for n in W.NAMES]].values,
                            rtol=1e-14, atol=0.0):
            same.append(s)
    put("6_every_setting_perturbs", not same, same)

    # 7
    v = pd.read_csv(W.OUT / "ar5_validation.csv")
    put("7_AR5_model_within_tier1_limits", bool(v.within.all()),
        {r.quantity + " " + r.gas: round(float(r.rel_error), 4) for _, r in v.iterrows()})
    t6 = pd.read_csv(W.OUT / "tier6_gwp100.csv")
    g6 = t6.drop_duplicates("gas")
    d6 = float(np.max(np.abs(g6.GWP100_model / g6.GWP100_AR6 - 1.0)))
    put("7_AR6_model_GWP100_within_2pct", d6 <= 0.02, d6)

    W.write_json(W.OUT / "checks.json", res)
    print("all checks passed" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
