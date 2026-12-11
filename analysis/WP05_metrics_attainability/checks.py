"""WP5 checks (results/checks.json).

 1 wp1            coverage, targets and negative-credit sets equal the model_correction preliminary
                  computation at TH = 20, 50, 100, 150 (wp5.py compare_wp1)
 2 gas_sum        B_{E,m} = B_{E,m}(CH4) + B_{E,m}(N2O) (linearity)
 3 permanent      b_{perm,m} = Psi_m (permanent removal of 1 kg CO2 is the CO2 pulse, reversed)
 4 ratio_def      alpha^{(s)}_{i,m} b_{i,m} = B^{(s)}_{E,m} wherever defined
 5 baseline_20gt   CT 100 yr, permanent removal only: about 20 Gt CO2 (upstream scenarios.py comment:
                  "requires about 20 gigatonnes of carbon dioxide over the century")
 6 rp_text        stated values: CT coverage at 150 yr exceeds 1 by 3 %;
                  dT coverage 0.63 at 100 yr; dT store crossover before 100 yr for soil
                  carbon (first-order, 25 yr) and wood products (55-yr fixed term)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"


def main() -> int:
    cmp = json.loads((OUT / "compare_wp1.json").read_text(encoding="utf-8"))
    t = pd.read_csv(OUT / "targets.csv")
    c = pd.read_csv(OUT / "credits.csv")
    r = pd.read_csv(OUT / "compensation_ratios.csv")
    a = pd.read_csv(OUT / "attainability.csv")
    out = {}
    out["wp1_max_rel_diff"], out["wp1_negative_sets_equal"] = cmp["max_rel_diff"], cmp["all_negative_sets_equal"]
    out["gas_sum_max_rel"] = float(t.gas_sum_check.abs().max())
    out["permanent_max_abs"] = float((c[c.measure == "beccs"].b_over_co2_pulse - 1).abs().max())
    m = r.merge(c[["ch4", "horizon_yr", "metric", "measure", "b"]], on=["ch4", "horizon_yr", "metric", "measure"])
    m = m.merge(t, on=["ch4", "horizon_yr", "metric", "unit"])
    m["target_s"] = np.where(m.gas == "pathway", m.B_E, np.where(m.gas == "CH4", m.B_E_CH4, m.B_E_N2O))
    d = m.dropna(subset=["alpha"])
    out["ratio_def_max_rel"] = float((d.alpha * d.b / d.target_s - 1).abs().max())
    perm = r[(r.ch4 == "non_fossil") & (r.measure == "beccs") & (r.gas == "pathway") & (r.metric == "CT") & (r.horizon_yr == 100)]
    out["permanent_only_CT100_Gt"] = float(perm.alpha.iloc[0] / 1e12)
    nf = a[a.ch4 == "non_fossil"].set_index(["metric", "horizon_yr"])
    out["CT150_coverage"] = float(nf.loc[("CT", 150.0), "coverage"])
    out["dT100_coverage"] = float(nf.loc[("dT", 100.0), "coverage"])
    out["dT100_negative"] = nf.loc[("dT", 100.0), "negative_credit"]
    ok = (out["wp1_max_rel_diff"] < 1e-12 and out["wp1_negative_sets_equal"] and out["gas_sum_max_rel"] < 1e-12
          and out["permanent_max_abs"] < 1e-12 and out["ratio_def_max_rel"] < 1e-12
          and 19.5 < out["permanent_only_CT100_Gt"] < 21.5 and round(out["CT150_coverage"] - 1, 2) == 0.03
          and round(out["dT100_coverage"], 2) == 0.63 and out["dT100_negative"] == "soil_carbon,wood_products")
    out["all_pass"] = bool(ok)
    (OUT / "checks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, v in out.items():
        print(f"  {k}: {v}")
    print("checks done" if ok else "checks FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
