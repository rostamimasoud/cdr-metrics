"""WP3 headline numbers (results/summary.json)."""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import wp3 as C


def rng(x):
    return [float(np.nanmin(x)), float(np.nanmax(x))]


def main() -> int:
    R = C.OUT
    out = {}
    st = pd.read_csv(R / "storage_by_metric.csv")
    stores = st[st.family.isin(C.FAMILIES) & st.store_exists]
    out["ratio_CRF_range_all_stores"] = rng(stores.ratio_CRF)
    out["ratio_CRF_range_by_family"] = {f: rng(s.ratio_CRF) for f, s in stores.groupby("family")}
    out["ratio_CRF_below_one_families"] = sorted(stores[stores.ratio_CRF < 1 - 1e-12].family.unique().tolist())
    out["ratio_CRF_shortest_store_by_TH"] = {f"TH{int(h)}": float(s[s.tau_bar_yr == s.tau_bar_yr.min()].ratio_CRF.max())
                                             for h, s in stores.groupby("horizon_yr")}
    out["species_removal_ratio"] = {f"{f}|TH{int(h)}": dict(CRF=float(r.ratio_CRF), dT=float(r.ratio_dT))
                                    for (f, h), r in st[st.family.str.startswith("Species")]
                                    .set_index(["family", "horizon_yr"]).iterrows() if h in (20, 100, 500)}
    xo = pd.read_csv(R / "dT_crossover.csv")
    out["dT_undefined_below_tau_yr"] = {f: {f"TH{int(h)}": float(t) for h, t in zip(s.horizon_yr, s.tau_bar_crossover_yr)}
                                        for f, s in xo.groupby("family")}
    out["dT_undefined_only_below_crossover"] = bool(xo.undefined_below_only.all())
    # No masking near the dT crossover (2026-11-16). What the draws say about cells near it:
    d = stores[stores.b_dT > 0]
    u = stores[stores.undefined_dT]
    out["dT_near_crossover"] = dict(
        defined_cells=int(len(d)), undefined_cells=int(len(u)),
        defined_but_some_draws_undefined=int((d.share_undefined_dT > 0).sum()),
        defined_but_over_5pct_draws_undefined=int((d.share_undefined_dT > 0.05).sum()),
        undefined_but_most_draws_defined=int((u.share_undefined_dT < 0.5).sum()),
        ratio_dT_max_defined=float(d.ratio_dT.max()),
        ratio_dT_range_by_family={f: rng(x.ratio_dT) for f, x in d.groupby("family")})

    ge = pd.read_csv(R / "gas_errors.csv")
    g = ge[(ge.gas != "CO2") & ge.eps_GWP.notna()]
    out["eps_pct_by_TH"] = {f"TH{int(h)}": dict(GWP=[100 * v for v in rng(s.eps_GWP)], GTP=[100 * v for v in rng(s.eps_GTP)],
                                               GWP_median=float(100 * s.eps_GWP.median()),
                                               GTP_median=float(100 * s.eps_GTP.median()))
                            for h, s in g.groupby("horizon_yr")}
    out["eps_GWP_max_abs_pct_all_TH"] = float(100 * g.eps_GWP.abs().max())
    gq = pd.read_csv(R / "gas_error_quantiles.csv")
    gq = gq[gq.gas.isin(g.gas.unique())]
    out["eps_uncertainty_halfwidth_pct_median_over_gases"] = {
        f"TH{int(h)}": {M: float(100 * ((s[f"eps_{M}_p95"] - s[f"eps_{M}_p05"]) / 2).median()) for M in ("GWP", "GTP")}
        for h, s in gq.groupby("horizon_yr") if h in (20, 100, 500)}
    key = gq[gq.gas.isin(["CH4", "N2O"]) & gq.horizon_yr.isin([20, 100, 500])]
    out["eps_quantiles_pct_CH4_N2O"] = {f"{r.gas}|TH{int(r.horizon_yr)}": {
        M: [float(100 * r[f"eps_{M}_p{q}"]) for q in ("05", "50", "95")] for M in ("GWP", "GTP")} for _, r in key.iterrows()}

    sq = pd.read_csv(R / "storage_ratio_quantiles.csv")
    sel = sq[(sq.family == "Exponential release") & sq.horizon_yr.isin([20, 100, 500])]
    tb = sel.tau_bar_yr.unique()
    pick = [tb[np.argmin(np.abs(np.log(tb / t)))] for t in (10, 50, 200)]
    out["ratio_quantiles_exp_release"] = {f"tau{t:.3g}|TH{int(h)}": dict(
        CRF=[float(r[f"ratio_CRF_p{q}"]) for q in ("05", "50", "95")],
        dT=[float(r[f"ratio_dT_p{q}"]) for q in ("05", "50", "95")], n_undefined_dT=int(r.n_undefined_dT))
        for _, r in sel[sel.tau_bar_yr.isin(pick)].iterrows() for t, h in [(r.tau_bar_yr, r.horizon_yr)]}

    tq = pd.read_csv(R / "translated_quantiles.csv.gz",
                     usecols=["gas", "family", "tau_bar_yr", "horizon_yr", "alpha_GWP_p05", "alpha_GWP_p50",
                              "alpha_GWP_p95", "alpha_CRF_p50", "alpha_GTP_p50", "p_storage_exceeds_CRF",
                              "p_storage_exceeds_dT", "n_undefined_dT"])
    t = tq[(tq.gas == "CH4") & (tq.family == "Exponential release") & (tq.horizon_yr == 100.0)]
    tb = t.tau_bar_yr.to_numpy()
    rows = {}
    for want in (10, 25, 50, 100, 200):
        r = t.iloc[int(np.argmin(np.abs(np.log(tb / want))))]
        rows[f"tau{r.tau_bar_yr:.3g}"] = dict(alpha_GWP_p05_p50_p95=[float(r.alpha_GWP_p05), float(r.alpha_GWP_p50),
                                                                   float(r.alpha_GWP_p95)],
                                              p_storage_exceeds_CRF=float(r.p_storage_exceeds_CRF),
                                              p_storage_exceeds_dT=None if np.isnan(r.p_storage_exceeds_dT)
                                              else float(r.p_storage_exceeds_dT),
                                              draws_dT_undefined=int(r.n_undefined_dT))
    out["CH4_exp_release_TH100_translated"] = rows

    h2 = json.loads((R / "h2_summary.json").read_text(encoding="utf-8"))
    df = pd.read_csv(R / "h2_crossover.csv")
    out["H1"] = h2["H1"]
    out["H2_measure_independence"] = h2["H2_measure_independence"]
    out["H2_methane_range_pct"] = {k: v for k, v in h2["H2_methane_range_pct"].items() if k != "by_horizon"}
    crf = df[df.store_metric == "CRF"]
    out["H2_CRF_all_gases_exceed_at_shortest_store"] = bool(crf.exceeds_at_shortest.all())
    out["H2_tau_star_CH4_yr"] = {f"{m}|{f}": {f"TH{int(h)}": float(v) for h, v in zip(s.horizon_yr, s.tau_star_yr)}
                                 for (m, f), s in df[df.gas == "CH4"].groupby(["store_metric", "family"])}
    out["H2_tau_star_median_over_gases_exp_release_yr"] = {
        m: {f"TH{int(h)}": float(np.nanmedian(s.tau_star_yr.replace(np.inf, np.nan))) for h, s in d.groupby("horizon_yr")}
        for m, d in df[df.family == "Exponential release"].groupby("store_metric")}
    out["H2_dT_share_gases_exceeding_at_shortest_defined_tau"] = {
        f: {f"TH{int(h)}": float(x.exceeds_at_shortest.mean()) for h, x in s.groupby("horizon_yr")}
        for f, s in df[df.store_metric == "dT"].groupby("family")}
    out["H2_afforestation_CRF_later_run_share"] = {f"TH{int(h)}": float((s.n_runs > 1).mean())
                                                   for h, s in df[(df.family == "Afforestation") &
                                                                  (df.store_metric == "CRF")].groupby("horizon_yr")}
    out["validation"] = json.loads((R / "validation.json").read_text(encoding="utf-8"))["passed"]
    out["consistency_wp2"] = json.loads((R / "consistency_wp2.json").read_text(encoding="utf-8"))
    out["same_draws_as_wp2"] = json.loads((R / "uncertainty_meta.json").read_text(encoding="utf-8"))[
        "same_draws_as_wp2_max_rel"]
    (R / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
