"""WP2 step 5 and headline numbers of the multi-gas atlas.

  - cumulative effect of non-fossil CH4: peak and sign change (from WP1 audit);
  - CO2 against a temporary store: kappa = D_i grows without bound in TH;
  - translation errors over all gases; uncertainty width; Sobol leaders;
  - tier-1 pass counts.
Writes results/summary.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rpwork.env import wp_dir
from rpwork.gases import atlas_model

HERE = Path(__file__).resolve().parent
RES = HERE / "results"


def main() -> int:
    out = {}
    aud = json.loads((wp_dir(1) / "results" / "non_fossil" / "audit.json").read_text(encoding="utf-8"))
    out["ch4_non_fossil_cumulative"] = aud["ch4_cumulative_effect"]

    m = atlas_model()
    from cipo.profiles import ExponentialRelease
    th = np.array([20.0, 100.0, 500.0, 1000.0, 5000.0])
    co2 = {}
    for tau in (50.0, 350.0):
        k = m.iagtp("CO2", th) / ExponentialRelease(tau=tau).cooling(m, th)
        co2[f"exp_tau{tau:g}"] = {f"TH{int(h)}": float(v) for h, v in zip(th, k)}
    out["co2_kappa_temporary_store"] = co2

    gf = pd.read_csv(RES / "gas_factors.csv")
    g = gf[(gf.gas != "CO2") & (gf.iGTP > 0)].copy()
    g["eGWP"], g["eGTP"] = g.GWP / g.iGTP - 1, g.GTP / g.iGTP - 1
    out["translation_error_pct"] = {
        f"TH{int(h)}": {"GWP_min": 100 * s.eGWP.min(), "GWP_median": 100 * s.eGWP.median(),
                        "GWP_max": 100 * s.eGWP.max(), "GTP_min": 100 * s.eGTP.min(),
                        "GTP_median": 100 * s.eGTP.median(), "GTP_max": 100 * s.eGTP.max()}
        for h, s in g.groupby("horizon_yr") if h in (20, 100, 500)}
    ch4 = g[g.gas == "CH4"].set_index("horizon_yr")
    out["ch4_translation_error_pct"] = {f"TH{int(h)}": {"GWP": 100 * ch4.loc[h, "eGWP"], "GTP": 100 * ch4.loc[h, "eGTP"]}
                                        for h in (20, 100, 500)}

    at = pd.read_csv(RES / "atlas.csv.gz")
    tb = at.tau_bar_yr.dropna().unique()
    t50 = tb[np.argmin(np.abs(np.log(tb / 50.0)))]
    s = at[(at.family == "Exponential release") & (at.tau_bar_yr == t50) & (at.kappa > 0)]
    width = {}
    for h, x in s.groupby("horizon_yr"):
        if h in (20, 100, 500):
            width[f"TH{int(h)}"] = {
                "all_median_pct": float(100 * ((x.kappa_p95 - x.kappa_p05) / x.kappa_p50).median()),
                "fixed_durability_median_pct": float(100 * ((x.kappa_p95_fixed_durability - x.kappa_p05_fixed_durability)
                                                           / x.kappa_p50_fixed_durability).median())}
    out["uncertainty_width_exp_tau50"] = {"tau_bar_yr": float(t50), **width}

    sob = pd.read_csv(RES / "sobol_cells.csv")
    lead = sob.sort_values("ST", ascending=False).groupby(["gas", "measure", "tau_bar_yr", "horizon_yr"],
                                                         dropna=False).head(1)
    out["sobol_leading_parameter_counts"] = lead.parameter.value_counts().to_dict()
    out["sobol_min_sum_S1"] = float(sob.groupby(["gas", "measure", "tau_bar_yr", "horizon_yr"], dropna=False)
                                    .S1.sum().min())

    t1 = pd.read_csv(RES / "tier1_summary.csv")
    out["tier1"] = t1[t1.lifetime_class == "all"].set_index("metric")[["n", "closed_pass", "grid_pass",
                                                                         "closed_err_max", "grid_err_max"]].to_dict("index")
    conv = pd.read_csv(RES / "tier1_step_convergence.csv")
    out["official_scheme_feedback_over_closed_form"] = (
        conv.groupby("dt_yr")[["agwp_cc500_grid_over_exact", "agtp_cc100_grid_over_exact"]].agg(["min", "max"])
        .round(3).to_dict())
    out["official_scheme_feedback_over_closed_form"] = {
        str(k): v for k, v in out["official_scheme_feedback_over_closed_form"].items()}
    (RES / "summary.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
