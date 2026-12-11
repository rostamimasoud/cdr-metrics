"""WP12 step 4: summary table of the six validation tiers.

Each row is read from the result file of the work package that ran the tier; nothing is recomputed
here. Tier 5 is a hypothesis test, not a validation, and is reported as the WP8 outcome.

Output (results/): validation_tiers.csv
"""
from __future__ import annotations

import sys

import pandas as pd

import wp12 as W


def tier1():
    t = pd.read_csv(W.WP2 / "tier1_summary.csv")
    t = t[t.lifetime_class != "all"]          # the file also holds an "all" row per metric
    g = t.groupby("metric").agg(n=("n", "sum"), closed=("closed_pass", "sum"), grid=("grid_pass", "sum"),
                                closed_max=("closed_err_max", "max"), grid_max=("grid_err_max", "max"))
    rows = []
    for m, r in g.iterrows():
        rows.append(dict(tier=1, test=f"AR6 Table 7.SM.7, {m}", criterion="GWP 2 %, GTP 5 %",
                         result=f"closed form {int(r.closed)}/{int(r.n)} within limit (max {100 * r.closed_max:.2f} %); "
                                f"official 0.1-yr scheme {int(r.grid)}/{int(r.n)} (max {100 * r.grid_max:.4f} %)",
                         passed=bool(r.grid == r.n), source="WP02 results/tier1_summary.csv"))
    return rows


def tier23():
    v = W.read_json(W.WP3 / "validation.json")
    return [
        dict(tier=2, test="permanent limit alpha(perm, s) = iGTP_s", criterion="machine precision",
             result=f"max relative deviation {v['tier2_permanent_equals_iGTP_max_rel']:.1e}",
             passed=v["tier2_permanent_equals_iGTP_max_rel"] < 1e-12, source="WP03 results/validation.json"),
        dict(tier=3, test=f"factorisation alpha = iGTP_s D_i ({v['tier3_factorisation_values']} values, "
                          f"{v['tier3_gases']} gases)", criterion="relative deviation < 1e-12",
             result=f"max {v['tier3_factorisation_max_rel']:.1e}",
             passed=v["tier3_factorisation_max_rel"] < 1e-12, source="WP03 results/validation.json"),
        dict(tier=3, test="D_i -> 1 for release families as storage time grows", criterion="tends to 1",
             result=f"max |D_i - 1| = {v['durable_limit_max_abs_D_minus_1_at_tau_1e7']:.1e} at 1e7 yr",
             passed=v["durable_limit_max_abs_D_minus_1_at_tau_1e7"] < 1e-3, source="WP03 results/validation.json"),
    ]


def tier4():
    t = pd.read_csv(W.WP1 / "gas_only" / "tables" / "table_val2_he_benchmark.csv")
    worst = float(t.difference_pct.abs().max())
    res = "; ".join(f"{r.this_study:.1f} vs {r.published:.0f} kg CO2/kg CH4 ({r.difference_pct:+.2f} %)"
                    for _, r in t.iterrows())
    return [dict(tier=4, test="published methane compensation ratios at 100 yr, gas-only",
                 criterion="within 1 %", result=res, passed=worst <= 1.0,
                 source="WP01 results/gas_only/tables/table_val2_he_benchmark.csv")]


def tier5():
    r = pd.read_csv(W.WP8 / "rules.csv")
    r = r[r.scenario == "AR6_Ch7"].set_index("rule")
    s, rows = r.loc["single"], []
    for rule in ("peak_20", "peak_30", "dT_20", "dT_30"):
        q = r.loc[rule]
        rows.append(dict(tier=5, test=f"two-basket rule {rule} vs single basket (H4)",
                         criterion="hypothesis test: either outcome is a result",
                         result=f"peak 0-100 yr {q.peak_abs_mK:.2f} vs {s.peak_abs_mK:.2f} mK; "
                                f"cost {q.cost_bn_usd:.0f} vs {s.cost_bn_usd:.0f} bn USD",
                         passed=None, source="WP08 results/rules.csv"))
    return rows


def tier6():
    v = pd.read_csv(W.OUT / "ar5_validation.csv")
    t = pd.read_csv(W.OUT / "tier6_gwp100.csv").drop_duplicates("gas").set_index("gas")
    rows = [dict(tier=6, test="AR5-configured model vs AR5 Table 8.A.1 and Table 8.7 (22 values)",
                 criterion="GWP 2 %, GTP 5 % (+ half unit for integer table values)",
                 result=f"{int(v.within.sum())}/{len(v)} within; largest {100 * v.rel_error.abs().max():.1f} % "
                        f"({v.loc[v.rel_error.abs().idxmax(), 'quantity']} "
                        f"{v.loc[v.rel_error.abs().idxmax(), 'gas']}, table value is an integer)",
                 passed=bool(v.within.all()), source="WP12 results/ar5_validation.csv")]
    for s in W.GASES:
        q = t.loc[s]
        rows.append(dict(tier=6, test=f"translated credits with GWP100, {s}",
                         criterion="report with AR5 and AR6 values",
                         result=f"eps AR5 ({q.GWP100_AR5:.0f}) {100 * q.eps_AR5:+.1f} %, "
                                f"AR6 ({q.GWP100_AR6:g}) {100 * q.eps_AR6:+.1f} %, model {100 * q.eps_model:+.1f} %",
                         passed=None, source="WP12 results/tier6_gwp100.csv"))
    return rows


def main() -> int:
    df = pd.DataFrame(tier1() + tier23() + tier4() + tier5() + tier6())
    df.to_csv(W.OUT / "validation_tiers.csv", index=False)
    with pd.option_context("display.max_colwidth", 140, "display.width", 250):
        print(df[["tier", "test", "result", "passed"]].to_string())
    print("tiers done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
