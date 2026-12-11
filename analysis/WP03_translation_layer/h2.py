"""WP3 step 5: test of H1 and H2.

H1 is the exact factorisation and the permanent limit, tested to machine
precision in validation.py; this script only collects the result.

H2, second sentence: "A measure-dependent error arises only when the
conventional metric is also applied to the store; we test whether that
storage-factor error exceeds the gas-factor error for stores of short mean
storage time." By the storage-by-metric remark, applying metric m to gas and store gives
alpha_m = M_s D_{i,m}, error (1 + eps^M_s)(D_{i,m}/D_{i,CT}) - 1, with
(m, M) = (CRF, GWP) or (dT, GTP). Compared per gas s, family i, tau_bar, TH:
    storage-factor error |D_{i,m}/D_{i,CT} - 1|   against   gas-factor error |eps^M_s|.
"Short" is not defined, so no threshold is set; the result is reported
as a function of tau_bar.
No cell is masked: for dT the shortest defined tau_bar lies just above the
crossover, where D_{i,dT} is very large, so the storage-factor error there exceeds
every gas error. That is a property of the endpoint metric, not round-off
(validation.py, crossover_smoothness). How robust it is to the parameter
uncertainty is in uncertainty.py (p_storage_exceeds_dT, n_undefined_dT).
  exceeds_at_shortest  the comparison at the shortest defined tau_bar of the grid
  tau_star_yr          upper end of the run of exceeding cells that starts at the
                       shortest defined tau_bar (log-linear interpolation of the
                       difference between grid points); NaN if that cell does not exceed
  n_runs               number of separate runs of exceeding cells (> 1: exceeds
                       again at long storage, e.g. afforestation under CRF)
  undefined_below_yr   for dT: D_{i,dT} is undefined below this tau_bar (b <= 0)
Gases with |eps| = 0 by definition (CO2) are skipped; trans-crotonaldehyde (RE 0) too.
Writes results/h2_crossover.csv, results/h2_summary.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import wp3 as C


def runs(flag):
    f = flag.astype(int)
    return int(f[0] + np.sum(np.diff(f) == 1)) if len(f) else 0


def main() -> int:
    ge = pd.read_csv(C.OUT / "gas_errors.csv")
    st = pd.read_csv(C.OUT / "storage_by_metric.csv")
    ge = ge[(ge.gas != "CO2") & ge.eps_GWP.notna()]
    st = st[st.family.isin(C.FAMILIES) & st.store_exists]
    xo = pd.read_csv(C.OUT / "dT_crossover.csv").set_index(["family", "horizon_yr"]).tau_bar_crossover_yr
    rows = []
    for (fam, h), s in st.groupby(["family", "horizon_yr"]):
        s = s.sort_values("tau_bar_yr")
        tau = s.tau_bar_yr.to_numpy()
        for m, M in C.PAIRS:
            se = np.abs(s[f"ratio_{m}"].to_numpy() - 1)
            ok = np.isfinite(se)
            t_ok, se_ok = tau[ok], se[ok]
            g = ge[ge.horizon_yr == h]
            for gas, eps in zip(g.gas, np.abs(g[f"eps_{M}"].to_numpy())):
                diff = se_ok - eps
                flag = diff > 0
                ts = np.nan
                if len(flag) and flag[0]:
                    k = np.argmin(flag) if not flag.all() else len(flag)
                    if k == len(flag):
                        ts = np.inf
                    else:      # zero of diff between t_ok[k-1] and t_ok[k], linear in log tau
                        x0, x1, y0, y1 = np.log(t_ok[k - 1]), np.log(t_ok[k]), diff[k - 1], diff[k]
                        ts = float(np.exp(x0 + (x1 - x0) * y0 / (y0 - y1)))
                rows.append(dict(gas=gas, family=fam, horizon_yr=h, store_metric=m, gas_metric=M,
                                 gas_error_abs=eps, exceeds_at_shortest=bool(len(flag) and flag[0]),
                                 shortest_defined_tau_yr=float(t_ok[0]) if len(t_ok) else np.nan,
                                 tau_star_yr=ts, n_runs=runs(flag), n_exceeding=int(flag.sum()),
                                 n_defined=int(len(flag)), storage_error_at_shortest=float(se_ok[0]),
                                 undefined_below_yr=float(xo.get((fam, h), np.nan)) if m == "dT" else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(C.OUT / "h2_crossover.csv", index=False, float_format="%.6g")

    val = json.loads((C.OUT / "validation.json").read_text(encoding="utf-8"))
    out = {"H1": {"factorisation_max_rel": val["tier3_factorisation_max_rel"],
                  "permanent_limit_max_rel": val["tier2_permanent_equals_iGTP_max_rel"],
                  "values_tested": val["tier3_factorisation_values"], "supported": val["passed"]["tier3_factorisation"]
                  and val["passed"]["tier2"]},
           "H2_measure_independence": {"eps_spread_across_measures_max_abs": val["h2_eps_measure_spread_max_abs"],
                                       "supported": val["passed"]["h2_measure_independent"]}}
    ge_all = pd.read_csv(C.OUT / "gas_errors.csv")
    ch4 = ge_all[ge_all.gas == "CH4"]
    out["H2_methane_range_pct"] = {
        "GWP_min": float(100 * ch4.eps_GWP.min()), "GWP_max": float(100 * ch4.eps_GWP.max()),
        "GTP_min": float(100 * ch4.eps_GTP.min()), "GTP_max": float(100 * ch4.eps_GTP.max()),
        "by_horizon": {f"TH{int(h)}": [float(100 * a), float(100 * b)]
                       for h, a, b in zip(ch4.horizon_yr, ch4.eps_GWP, ch4.eps_GTP)},
        "stated_in_RP": "GWP -6 to -12 %, GTP -40 to -90 %, horizons 20-500 yr"}
    summ = {}
    for (m, fam, h), s in df.groupby(["store_metric", "family", "horizon_yr"]):
        summ.setdefault(m, {}).setdefault(fam, {})[f"TH{int(h)}"] = {
            "share_gases_exceeding_at_shortest": float(s.exceeds_at_shortest.mean()),
            "tau_star_median_yr": float(np.nanmedian(s.tau_star_yr.replace(np.inf, np.nan)))
            if s.tau_star_yr.notna().any() else None,
            "share_gases_with_later_runs": float((s.n_runs > 1).mean()),
            "storage_error_at_shortest": float(s.storage_error_at_shortest.iloc[0]),
            "shortest_defined_tau_yr": float(s.shortest_defined_tau_yr.iloc[0])}
    out["H2_storage_vs_gas_error"] = summ
    key = df[df.gas.isin(["CH4", "CH4_fossil", "N2O", "HFC-134a", "SF6"]) & df.horizon_yr.isin([20, 100, 500])]
    out["H2_key_gases"] = key[["gas", "family", "horizon_yr", "store_metric", "gas_error_abs", "exceeds_at_shortest",
                               "tau_star_yr", "n_runs", "undefined_below_yr"]].to_dict("records")
    (C.OUT / "h2_summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "H2_key_gases"}, indent=1, default=float)[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
