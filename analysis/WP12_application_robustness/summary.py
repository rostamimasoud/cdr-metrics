"""WP12 step 1: the reporting list for the agricultural pathway under each metric.

Items 1-6 and 9 of the list were computed in WP5 (targets, per-unit compensation) and WP6
(least-cost portfolios, cost shares, net-temperature series, residual warming, peak deviation,
capacity status, benchmarks, cost of metric ambiguity, alpha_R); they are collected here from the
WP6 result files, not recomputed (checks.py recomputes the costs in closed form). Where a metric is
not attainable within capacity, the uncapped least-cost portfolio and the largest
attainable fraction are reported (wp12.report_rows).

Items 7-8 are new (unit and portfolio level):
  * translated_units.csv   unit level, rpwork.translation.translate for every agricultural measure
                           and gas (non-fossil CH4, N2O; methane removal for CH4 only: it
                           cannot offset N2O) and every TH: alpha, alpha_GWP, alpha_GTP
                           (Definition 3), alpha_CRF, alpha_dT (Remark), gas and storage errors.
  * portfolio_credits.csv  portfolio level: credit_i = alpha_i / D_{i,m} = alpha_i b_{i,m} / Psi_m
                           (t CO2-e in the gas-metric unit of m: GWP for CRF, GTP for dT, iGTP for
                           CT, rpwork.translation.GAS_METRIC); the credits of a portfolio that meets
                           metric m sum to B_E,m / Psi_m. The same deployment credited with the
                           cumulative-temperature storage factor (credit_CT_store = alpha_i / D_{i,CT},
                           Definition 3) is given next to it; the ratio of the two is the storage
                           factor of the Remark.
  * traditional_error.csv  error introduced by traditional metrics (eq. error): per TH the
                           warming-weighted gas-factor error sum_s w_s |eps^M_s|, M = GWP, GTP,
                           w_s = share of gas s in B_E,CT, and its signed form.

Outputs (results/): section6_summary.csv, benchmarks.csv, robust_summary.csv, translated_units.csv,
portfolio_credits.csv, traditional_error.csv, summary_meta.json.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import wp12 as W
from rpwork import metrics as Mt
from rpwork import models as M
from rpwork import translation as T

UNIT_METRICS = ("GWP", "GTP", "CRF", "dT", "CT")


def section6() -> pd.DataFrame:
    o = W.report_rows(W.wp6_optima())
    keep = ["horizon_yr", "metric", "reported", "coverage_capped", "B_E", "cost_bn_usd",
            "residual_warming_share", "peak_abs_dT_net_mK", "dT_net_TH_mK", "E_CRF", "E_dT", "E_CT"]
    for n in W.NAMES:
        keep += [f"b_{n}", f"alpha_{n}_Mt", f"cool_share_{n}", f"cost_share_{n}", f"at_cap_{n}"]
    t5 = pd.read_csv(W.WP5 / "targets.csv")
    t5 = t5[t5.ch4 == "non_fossil"][["horizon_yr", "metric", "B_E_CH4", "B_E_N2O"]]
    out = o[keep].merge(t5, on=["horizon_yr", "metric"], how="left")
    out["ch4_share_of_target"] = out.B_E_CH4 / out.B_E
    return out.sort_values(["horizon_yr", "metric"]).reset_index(drop=True)


def benchmarks() -> pd.DataFrame:
    b = pd.read_csv(W.WP6 / "benchmarks.csv")
    return b[b.ch4 == "non_fossil"].drop(columns="ch4").reset_index(drop=True)


def robust_summary() -> pd.DataFrame:
    r = W.wp6_robust()
    cols = ["horizon_yr", "caps", "simultaneous_coverage", "alpha_R_exists", "alpha_R_solved",
            "min_C_star_bn_usd", "argmin_metric", "C_R_bn_usd", "dC_amb_bn_usd", "dC_amb_rel", "binding"]
    cols += [f"alpha_{n}_Mt" for n in W.NAMES]
    return r[[c for c in cols if c in r.columns]].reset_index(drop=True)


def translated_units(cm, measures) -> pd.DataFrame:
    rows = []
    for iv in measures:
        gases = ("CH4",) if iv.name == "methane_removal" else W.GASES
        for s in gases:
            for h in W.HORIZONS:
                for met in UNIT_METRICS:
                    d = T.translate(cm, s, iv, h, met).as_dict()
                    d.update(measure_key=iv.name, gas_key=s)
                    rows.append(d)
    return pd.DataFrame(rows)


def portfolio_credits(cm, measures, s6: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in s6.iterrows():
        h, m = float(r.horizon_yr), r.metric
        psi = float(T.co2_effect(cm, m, h))
        psi_ct = float(T.co2_effect(cm, "CT", h))
        a = W.alpha_of(r)
        b = W.credits_of(r)
        b_ct = np.array([Mt.credit(cm, iv, "CT", h) for iv in measures])
        cr = a * b / psi
        cr_ct = a * b_ct / psi_ct
        for n, ai, bi, ci, cc in zip(W.NAMES, a, b, cr, cr_ct):
            rows.append(dict(horizon_yr=h, metric=m, reported=r.reported, unit=T.GAS_METRIC[m],
                             measure=n, alpha_Mt=ai / W.MT, D_im=(psi / bi) if bi > 0 else np.nan,
                             credit_Mt_CO2e=ci / W.MT, credit_CT_store_Mt_CO2e=cc / W.MT,
                             storage_ratio=(cc / ci) if ci > 0 else np.nan))
        rows.append(dict(horizon_yr=h, metric=m, reported=r.reported, unit=T.GAS_METRIC[m], measure="total",
                         alpha_Mt=a.sum() / W.MT, credit_Mt_CO2e=cr.sum() / W.MT,
                         credit_CT_store_Mt_CO2e=cr_ct.sum() / W.MT,
                         target_Mt_CO2e=float(r.B_E) / psi / W.MT,
                         storage_ratio=cr_ct.sum() / cr.sum()))
    return pd.DataFrame(rows)


def traditional_error(cm, pathway) -> pd.DataFrame:
    by_gas = {s: M.species_pathway(pathway, [s]) for s in W.GASES}
    rows = []
    for h in W.HORIZONS:
        be = float(Mt.target(cm, pathway, "CT", h))
        be_s = {s: float(Mt.target(cm, p, "CT", h)) for s, p in by_gas.items()}
        r = dict(horizon_yr=h, B_E_CT=be, sum_check=sum(be_s.values()) / be - 1.0)
        for M_ in ("GWP", "GTP"):
            tot = sgn = 0.0
            for s in W.GASES:
                eps = float(T.translation_error(cm, s, h, M_))
                w = be_s[s] / be
                r[f"w_{s}"], r[f"eps_{M_}_{s}"] = w, eps
                tot += w * abs(eps)
                sgn += w * eps
            r[f"weighted_abs_eps_{M_}"], r[f"weighted_eps_{M_}"] = tot, sgn
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> int:
    cm, ms, pw = W.CASE.model, W.CASE.measures, W.CASE.pathway
    s6 = section6()
    s6.to_csv(W.OUT / "section6_summary.csv", index=False)
    benchmarks().to_csv(W.OUT / "benchmarks.csv", index=False)
    robust_summary().to_csv(W.OUT / "robust_summary.csv", index=False)
    tu = translated_units(cm, ms)
    tu.to_csv(W.OUT / "translated_units.csv", index=False)
    pc = portfolio_credits(cm, ms, s6)
    pc.to_csv(W.OUT / "portfolio_credits.csv", index=False)
    te = traditional_error(cm, pw)
    te.to_csv(W.OUT / "traditional_error.csv", index=False)

    tot = pc[pc.measure == "total"]
    met = tot[tot.reported == "capped"]
    meta = dict(
        reported_uncapped=[f"{r.metric} {r.horizon_yr:.0f}" for _, r in s6[s6.reported == "uncapped"].iterrows()],
        credits_over_target=[float((tot.credit_Mt_CO2e / tot.target_Mt_CO2e).min()),
                             float((tot.credit_Mt_CO2e / tot.target_Mt_CO2e).max())],
        max_rel_credit_minus_target=float(np.max(np.abs(tot.credit_Mt_CO2e / tot.target_Mt_CO2e - 1.0))),
        n_capped_reported=int(len(met)),
        gas_error_measure_spread=float(tu.groupby(["gas_key", "horizon", "metric"]).gas_error
                                       .agg(lambda x: x.max() - x.min()).max()),
        weighted_abs_eps_GWP_range=[float(te.weighted_abs_eps_GWP.min()), float(te.weighted_abs_eps_GWP.max())],
        weighted_abs_eps_GTP_range=[float(te.weighted_abs_eps_GTP.min()), float(te.weighted_abs_eps_GTP.max())],
    )
    W.write_json(W.OUT / "summary_meta.json", meta)
    print(s6[["horizon_yr", "metric", "reported", "coverage_capped", "cost_bn_usd",
              "residual_warming_share", "peak_abs_dT_net_mK"]].round(3).to_string())
    print(tot[["horizon_yr", "metric", "unit", "credit_Mt_CO2e", "target_Mt_CO2e", "credit_CT_store_Mt_CO2e",
               "storage_ratio"]].round(4).to_string())
    print(te[["horizon_yr", "w_CH4", "eps_GWP_CH4", "eps_GWP_N2O", "weighted_abs_eps_GWP",
              "eps_GTP_CH4", "eps_GTP_N2O", "weighted_abs_eps_GTP"]].round(4).to_string())
    print(meta)
    print("summary done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
