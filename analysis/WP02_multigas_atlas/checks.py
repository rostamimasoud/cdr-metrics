"""WP2 acceptance checks.

1. Spot check against the corrected baseline (WP01 results/non_fossil): SI table S5
   (table1_compensation_ratios, CH4/N2O) and S10 (table6_atlas, eight gases),
   recomputed with the atlas machinery at the exact storage times.
2. Factorisation (tier 3): iAGTP_s / b_i = iGTP_s * D_i for every gas, cell and
   horizon in full precision (< 1e-12); the written CSVs agree to their 6-figure
   rounding (< 5e-5); permanent row = iGTP; central kappa inside [p05, p95].
3. Uncertainty inputs: one-at-a-time effect of the RE and lifetime ranges on
   GWP/GTP for the six gases of AR6 Tables 7.SM.8-13, against the published
   radiative-efficiency (+ chemistry) and lifetime components (diagnostic, the
   model response to a one-sided +u change; no pass/fail).
4. D -> 1 for the release families as tau_bar grows (tier 3 preview).
Writes results/checks.json and results/uncertainty_input_check.csv. Exit 1 on failure.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import atlas as A
import params as P
from cipo.profiles import ExponentialRelease
from rpwork.env import wp_dir
from rpwork.gases import CH7, atlas_model, load_gases

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
D1B = wp_dir(1) / "results" / "non_fossil" / "tables"
UPSTREAM_KEYS = {"HFC32": "HFC-32", "CH4": "CH4", "CH4_fossil": "CH4_fossil", "HFC134a": "HFC-134a",
                 "CFC11": "CFC-11", "N2O": "N2O", "SF6": "SF6", "PFC14": "PFC-14"}
AR6_SM_TABLES = {"CH4": "CH4", "N2O": "N2O", "HFC-32": "HFC-32", "HFC-134a": "HFC-134a",
                 "CFC-11": "CFC-11", "PFC-14": "PFC-14"}


def spot_check(m):
    out = []
    t1 = pd.read_csv(D1B / "table1_compensation_ratios.csv")
    for _, r in t1.iterrows():
        iv = ExponentialRelease(tau=float(r.mean_storage_time_yr)) if np.isfinite(r.mean_storage_time_yr) else None
        for gas in ("CH4", "N2O"):
            for h in (20.0, 100.0, 500.0):
                b = iv.cooling(m, h) if iv else m.iagtp("CO2", h)
                k = float(m.iagtp(gas, h) / b)
                out.append(dict(table="S5", gas=gas, tau=r.mean_storage_time_yr, horizon=h,
                                d1b=r[f"alpha_{gas}_TH{int(h)}"], atlas=k))
    t6 = pd.read_csv(D1B / "table6_atlas.csv")
    for _, r in t6.iterrows():
        for tau in (25, 55, 120, 350):
            k = float(m.iagtp(UPSTREAM_KEYS[r.species], r.horizon_yr) /
                      ExponentialRelease(tau=float(tau)).cooling(m, r.horizon_yr))
            out.append(dict(table="S10", gas=r.species, tau=tau, horizon=r.horizon_yr,
                            d1b=r[f"alpha_tau{tau}"], atlas=k))
    df = pd.DataFrame(out)
    df["rel_diff"] = df.atlas / df.d1b - 1
    return df


def atlas_consistency():
    at = pd.read_csv(OUT / "atlas.csv.gz")
    gf = pd.read_csv(OUT / "gas_factors.csv")
    sf = pd.read_csv(OUT / "storage_factors.csv")
    x = at.merge(gf[["gas", "horizon_yr", "iGTP"]], on=["gas", "horizon_yr"]).merge(
        sf[["family", "tau_bar_yr", "horizon_yr", "D"]], on=["family", "tau_bar_yr", "horizon_yr"],
        how="left")
    perm = x.family == "Permanent removal"
    x.loc[perm, "D"] = sf.loc[sf.family == "Permanent removal"].set_index("horizon_yr").D.reindex(
        x.loc[perm, "horizon_yr"]).values
    fact = float(np.nanmax(np.abs(x.kappa / (x.iGTP * x.D) - 1)))
    perm_err = float(np.nanmax(np.abs(x.loc[perm, "kappa"] / x.loc[perm, "iGTP"] - 1)))
    ok = x.dropna(subset=["kappa_p05", "kappa_p95"])
    lo, hi = np.minimum(ok.kappa_p05, ok.kappa_p95), np.maximum(ok.kappa_p05, ok.kappa_p95)
    inside = float(((ok.kappa >= lo) & (ok.kappa <= hi)).mean())
    return dict(rows=len(at), factorisation_max_rel=fact, permanent_equals_iGTP_max_rel=perm_err,
                share_central_inside_5_95=inside, rows_with_nan_quantiles=int(len(x) - len(ok)),
                negative_kappa_rows=int((at.kappa < 0).sum()))


def uncertainty_inputs(m, gases):
    by_key = {g.key: g for g in gases}
    rows = []
    for key, fname in AR6_SM_TABLES.items():
        g = by_key[key]
        u_re, u_tau, _ = P.gas_ranges(g)
        tab = pd.read_csv(CH7 / f"metrics_uncertainty{fname}.csv", skipinitialspace=True)
        tab.columns = [c.strip().lstrip("# ") for c in tab.columns]
        for _, r in tab.iterrows():
            met = r.Metric.strip()
            kind, h = met[:3], float(met[3:])
            f = m.gwp if kind == "GWP" else m.gtp
            base = float(f(key, h))
            mre = m.with_perturbation(re_scale={key: 1 + u_re})
            mtau = m.with_perturbation(tau_scale={key: 1 + u_tau})
            # one-sided +u response, in % of the best estimate
            d_re = 100 * abs(float((mre.gwp if kind == "GWP" else mre.gtp)(key, h)) / base - 1)
            d_tau = 100 * abs(float((mtau.gwp if kind == "GWP" else mtau.gtp)(key, h)) / base - 1)
            ar6_re = float(np.hypot(r.RE_err, r.Chemistry_err))
            rows.append(dict(gas=key, metric=met, model_RE_pct=d_re, ar6_RE_chem_pct=ar6_re,
                             model_lifetime_pct=d_tau, ar6_lifetime_pct=float(r.Lifetime_err)))
    return pd.DataFrame(rows)


def factorisation_in_memory(m, gases):
    """Tier 3 on every gas x cell x horizon: iAGTP_s / b_i against iGTP_s * D_i, full precision."""
    psi = m.iagtp("CO2", A.TH)
    ia = np.array([m.iagtp(g.key, A.TH) for g in gases])                       # G x H
    b = np.array([A.cooling(m, f, t, A.TH) for f, t in A.cells()])             # C x H
    direct = ia[:, None, :] / b[None, :, :]
    fact = (ia / psi)[:, None, :] * (psi / b)[None, :, :]
    ok = direct != 0                       # trans-crotonaldehyde has RE = 0 in Table 7.SM.7
    return float(np.max(np.abs(fact[ok] / direct[ok] - 1)))


def durable_limit(m):
    out = {}
    for fam in A.FAMILIES:
        if fam == "Afforestation":
            continue                       # growth phase: D does not tend to 1 (storage-factor definition)
        out[fam] = {f"TH{int(h)}": float(m.iagtp("CO2", h) / A.cooling(m, fam, 1e7, [h])[0]) for h in (20.0, 100.0, 500.0)}
    return out


def main() -> int:
    gases = load_gases()
    m = atlas_model(gases)
    sc = spot_check(m)
    sc.to_csv(OUT / "spot_check_d1b.csv", index=False, float_format="%.6g")
    cons = atlas_consistency()
    cons["factorisation_in_memory_max_rel"] = factorisation_in_memory(m, gases)
    unc = uncertainty_inputs(m, gases)
    unc.to_csv(OUT / "uncertainty_input_check.csv", index=False, float_format="%.3g")
    lim = durable_limit(m)
    res = dict(
        spot_check=dict(n=len(sc), max_abs_rel_diff_S5=float(sc[sc.table == "S5"].rel_diff.abs().max()),
                        max_abs_rel_diff_S10=float(sc[sc.table == "S10"].rel_diff.abs().max()),
                        worst=sc.loc[sc.rel_diff.abs().idxmax()].to_dict()),
        atlas=cons,
        uncertainty_inputs=dict(max_abs_diff_RE_pct=float((unc.model_RE_pct - unc.ar6_RE_chem_pct).abs().max()),
                                max_abs_diff_lifetime_pct=float((unc.model_lifetime_pct - unc.ar6_lifetime_pct).abs().max())),
        durable_limit_D=lim,
    )
    (OUT / "checks.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    print(json.dumps(res, indent=2, default=float))
    print(unc.to_string(index=False))
    # Baseline CSVs carry 6 figures (1e-5). SF6 differs by 0.083 % because upstream rounds
    # its RE to 0.567 W m-2 ppb-1 (Hodnebrog et al. 2020: 0.56657) and its molar mass.
    tol = np.where(sc.gas == "SF6", 1e-3, 1e-5)
    res["spot_check"]["all_within_tolerance"] = bool((sc.rel_diff.abs() <= tol).all())
    fail = (not res["spot_check"]["all_within_tolerance"]
            or cons["factorisation_in_memory_max_rel"] > 1e-12
            or cons["factorisation_max_rel"] > 5e-5          # CSVs are written to 6 figures
            or cons["permanent_equals_iGTP_max_rel"] > 1e-12)
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
