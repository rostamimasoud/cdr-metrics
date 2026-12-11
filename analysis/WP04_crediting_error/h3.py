"""WP4 step 5: test of H3: "Relative to IRF-based compensation, current crediting
practice (GWP100 CO2-equivalence combined with a tonne-year equivalence for the store)
misstates the cost and the residual warming of compensation most for the agricultural
sector, where methane and nitrous oxide dominate."

Error measures of the current-rule portfolio, both relative to the IRF optimum of the
same pathway and horizon (crediting_error.py):
  cost          |C(alpha_rule) / C(alpha_IRF) - 1|
  CT residual   |1 - E_CT|, E_CT = sum_i alpha_rule,i b_{i,CT} / B_E,CT: the share of the
                sector's cumulative warming that the rule leaves uncompensated (E < 1) or
                overcompensates (E > 1), while the rule itself reports neutrality
  residual warming  |W(alpha_rule) / W(alpha_IRF) - 1|, W = int_0^TH dT_net^2 dt
                (quadratic residual warming); ill-conditioned where the IRF optimum
                tracks almost perfectly (W_IRF -> 0, e.g. agriculture at TH = 20 yr), hence also
  residual share    |W(alpha_rule) - W(alpha_IRF)| / W(0), W(0) the residual warming with no
                measures: the same quantity on the scale of the warming being offset
A cell is one (deployment, rule, GWP set, TH, methane case, cap variant); the main
deployment is co-temporal, t0 is reported as a note. Agriculture has nine SSP
values per cell, energy one. Verdict per cell: "agriculture larger" if every SSP value
exceeds energy, "energy larger" if every SSP value is below, otherwise "mixed".
Only cells where both the rule and the IRF problem are attainable are compared; a cell in
which that holds for fewer than all nine SSPs is labelled incomplete and not counted (with
the k-scaled caps this happens at TH >= 50 yr under co-temporal deployment, so the uncapped
cells are the complete test over the whole horizon range).

Outputs: results/h3_cells.csv, results/h3_summary.json.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import wp4 as W

MEASURES = {"cost": lambda d: (d.cost_ratio - 1).abs(),
            "CT_residual": lambda d: (1 - d.E_CT).abs(),
            "residual_warming": lambda d: (d.residual_warming_ratio - 1).abs(),
            "residual_share": lambda d: d.residual_share_diff.abs()}
KEYS = ["deploy", "rule", "gwp", "horizon_yr", "ch4", "caps"]


def cells(rule: pd.DataFrame) -> pd.DataFrame:
    d = rule[rule.feasible & rule.cost_ratio.notna()].copy()
    for m, f in MEASURES.items():
        d[f"err_{m}"] = f(d)
    ag = d[d.sector == "agriculture"]
    en = d[d.sector == "energy"].set_index(KEYS)
    rows = []
    for key, g in ag.groupby(KEYS):
        if key not in en.index:
            continue
        e = en.loc[key]
        r = dict(zip(KEYS, key), n_ssp=len(g))
        for m in MEASURES:
            a = g[f"err_{m}"].to_numpy()
            ev = float(e[f"err_{m}"])
            r[f"ag_min_{m}"], r[f"ag_max_{m}"], r[f"energy_{m}"] = a.min(), a.max(), ev
            if len(g) < len(W.SSP_LABELS):
                r[f"verdict_{m}"] = f"incomplete ({len(g)}/{len(W.SSP_LABELS)} SSPs)"
            else:
                r[f"verdict_{m}"] = ("agriculture larger" if np.all(a > ev) else
                                     "energy larger" if np.all(a < ev) else "mixed")
            # sign of the error: does the rule over- or under-state?
            col = {"cost": "cost_ratio", "CT_residual": "E_CT", "residual_warming": "residual_warming_ratio",
                   "residual_share": "residual_share_diff"}[m]
            r[f"ag_{col}_min"], r[f"ag_{col}_max"] = float(g[col].min()), float(g[col].max())
            r[f"energy_{col}"] = float(e[col])
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> int:
    rule = pd.read_csv(W.OUT / "rule_portfolios.csv")
    c = cells(rule)
    c.to_csv(W.OUT / "h3_cells.csv", index=False)
    out = {"cells_compared": {}, "verdicts": {}}
    for (dep, caps), g in c.groupby(["deploy", "caps"]):
        tag = f"{dep}/{caps}"
        out["cells_compared"][tag] = int(len(g))
        out["verdicts"][tag] = {m: g[f"verdict_{m}"].value_counts().to_dict() for m in MEASURES}
        main_case = g[g.ch4 == "non_fossil"]
        out["verdicts"][tag + "/non_fossil_by_rule"] = {
            f"{r}/{gw}": {m: gg[f"verdict_{m}"].value_counts().to_dict() for m in MEASURES}
            for (r, gw), gg in main_case.groupby(["rule", "gwp"])}
    # cells not compared because a problem is unattainable within the caps
    feas = rule[(rule.caps == "capped")]
    out["capped_rule_unattainable"] = (feas[~feas.feasible].groupby(["deploy", "sector", "rule", "gwp"])
                                       .horizon_yr.apply(lambda s: sorted(set(s))).astype(str).to_dict())
    out["capped_rule_unattainable"] = {"/".join(k): v for k, v in out["capped_rule_unattainable"].items()}
    W.write_json(W.OUT / "h3_summary.json", out)
    for tag in out["cells_compared"]:
        print(f"  {tag}: {out['cells_compared'][tag]} cells; "
              + "; ".join(f"{m}: {v}" for m, v in out["verdicts"][tag].items()))
    print("h3 done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
