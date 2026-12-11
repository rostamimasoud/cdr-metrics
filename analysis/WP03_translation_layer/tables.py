"""WP3 step 2: central tables of the translation layer.

  gas_errors.csv            every gas x TH: iGTP, GWP, GTP, eps_GWP, eps_GTP (Corollary 1)
  gas_errors_fine.csv.gz    the same on the 41-point horizon grid
  storage_by_metric.csv     every cell (family x tau_bar, permanent removal, species
                            removal of CH4_gas) x TH: b_{i,m}, D_{i,m} for m = CRF,
                            dT, CT, D_{i,m}/D_{i,CT} (Remark), and share_undefined_dT
  storage_by_metric_fine.csv.gz  the same on the fine horizon grid
  dT_crossover.csv          per family and TH: mean storage time below which
                            b_{i,dT} <= 0, so that D_{i,dT} is undefined (Methods)
  consistency_wp2.json      agreement with the WP2 factor tables

D_{i,m} is left undefined (NaN) only where b_{i,m} <= 0. No other
cell is masked: just above the dT crossover D_{i,dT} is
large because the store's endpoint cooling at TH is close to zero; the values are
exact (validation.py) and are what the storage-by-metric remark describes as growing without
bound. share_undefined_dT (dT_share.py) is the share of the WP2 draws in which the
store has already turned to net warming at TH, reported next to the central value.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import dT_share as K
import wp3 as C
from rpwork import translation as T
from rpwork.gases import atlas_model, load_gases


def gas_table(m, gases, horizons):
    rows = []
    for g in gases:
        ig = T.gas_factor(m, g.key, horizons, "iGTP")
        gw = T.gas_factor(m, g.key, horizons, "GWP")
        gt = T.gas_factor(m, g.key, horizons, "GTP")
        ok = ig != 0                      # trans-crotonaldehyde: RE = 0 in Table 7.SM.7
        for j, h in enumerate(horizons):
            rows.append(dict(gas=g.key, name=g.name, category=g.category, lifetime_yr=g.lifetime,
                             horizon_yr=h, iGTP=ig[j], GWP=gw[j], GTP=gt[j],
                             eps_GWP=gw[j] / ig[j] - 1 if ok[j] else np.nan,
                             eps_GTP=gt[j] / ig[j] - 1 if ok[j] else np.nan))
    return pd.DataFrame(rows)


def storage_table(m, horizons, share):
    """share: cells x horizons, share of the WP2 draws with b_{i,dT} <= 0 (dT_share.py)."""
    rows = []
    psi = {k: T.co2_effect(m, k, horizons) for k in C.METRICS}
    for ci, (fam, tb) in enumerate(C.cells()):
        iv = C.measure(fam, tb)
        if iv is None:
            b = {k: np.full(len(horizons), np.nan) for k in C.METRICS}
        else:
            b = T.credits(m, iv, horizons)
        d = {k: np.where(b[k] > 0, psi[k] / np.where(b[k] > 0, b[k], 1.0), np.nan) for k in C.METRICS}
        for j, h in enumerate(horizons):
            r = dict(family=fam, tau_bar_yr=tb, horizon_yr=h, store_exists=iv is not None)
            for k in C.METRICS:
                r[f"b_{k}"] = b[k][j]
                r[f"D_{k}"] = d[k][j]
                r[f"undefined_{k}"] = bool(iv is not None and b[k][j] <= 0)
            r["share_undefined_dT"] = share[ci, j]
            r["ratio_CRF"] = d["CRF"][j] / d["CT"][j]
            r["ratio_dT"] = d["dT"][j] / d["CT"][j]
            rows.append(r)
    return pd.DataFrame(rows)


def dT_crossover(m, st):
    """Mean storage time at which b_{i,dT}(TH) changes sign, by bisection in log tau_bar."""
    rows = []
    for fam in C.FAMILIES:
        for h in C.TH:
            s = st[(st.family == fam) & (st.horizon_yr == h) & st.store_exists].sort_values("tau_bar_yr")
            und = s.undefined_dT.to_numpy()
            taus = s.tau_bar_yr.to_numpy()
            contiguous = bool(np.all(np.diff(und.astype(int)) <= 0))   # undefined only below a tau_bar
            tc = np.nan
            if und.any() and not und.all():
                lo, hi = taus[und][-1], taus[~und][0]

                def f(lt):
                    iv = C.measure(fam, float(np.exp(lt)))
                    return float(T.credits(m, iv, h)["dT"])

                tc = float(np.exp(brentq(f, np.log(lo), np.log(hi), xtol=1e-10)))
            sh = s.share_undefined_dT.to_numpy()
            rows.append(dict(family=fam, horizon_yr=h, n_undefined=int(und.sum()), n_cells=len(und),
                             undefined_below_only=contiguous, tau_bar_crossover_yr=tc,
                             ratio_dT_max_defined=float(s.ratio_dT.max()),
                             # cells defined at central values although some draws are not, and
                             # cells undefined at central values although most draws are defined
                             n_defined_some_draws_undefined=int(np.sum(~und & (sh > 0))),
                             n_undefined_most_draws_defined=int(np.sum(und & (sh < 0.5)))))
    return pd.DataFrame(rows)


def consistency(gf, st):
    """Agreement with WP2 (6-figure CSVs)."""
    w2 = C.A2.OUT
    g2 = pd.read_csv(w2 / "gas_factors.csv")
    x = gf.merge(g2[["gas", "horizon_yr", "iGTP", "GWP", "GTP"]], on=["gas", "horizon_yr"], suffixes=("", "_wp2"))
    out = {f"{k}_max_rel": float(np.nanmax(np.abs(x[k] / x[f"{k}_wp2"] - 1))) for k in ("iGTP", "GWP", "GTP")}
    s2 = pd.read_csv(w2 / "storage_factors.csv")
    key = lambda d: d.assign(tau_key=d.tau_bar_yr.map(lambda v: float(f"{v:.6g}")))   # CSVs carry 6 figures
    y = key(st).merge(key(s2)[["family", "tau_key", "horizon_yr", "D"]], on=["family", "tau_key", "horizon_yr"],
                      validate="1:1")
    out["D_CT_max_rel"] = float(np.nanmax(np.abs(y.D_CT / y.D - 1)))
    out["rows_compared"] = {"gas": len(x), "storage": len(y)}
    return out


def main() -> int:
    C.OUT.mkdir(exist_ok=True)
    gases = load_gases()
    m = atlas_model(gases)
    gf = gas_table(m, gases, C.TH)
    gf.to_csv(C.OUT / "gas_errors.csv", index=False, float_format="%.8g")
    gas_table(m, gases, C.TH_FINE)[["gas", "horizon_yr", "iGTP", "GWP", "GTP", "eps_GWP", "eps_GTP"]].to_csv(
        C.OUT / "gas_errors_fine.csv.gz", index=False, float_format="%.6g")
    share, _ = K.undefined_share(np.concatenate([C.TH, C.TH_FINE]))
    st = storage_table(m, C.TH, share[:, :len(C.TH)])
    st.to_csv(C.OUT / "storage_by_metric.csv", index=False, float_format="%.8g")
    storage_table(m, C.TH_FINE, share[:, len(C.TH):]).to_csv(C.OUT / "storage_by_metric_fine.csv.gz",
                                                             index=False, float_format="%.6g")
    xo = dT_crossover(m, st)
    xo.to_csv(C.OUT / "dT_crossover.csv", index=False, float_format="%.6g")
    cons = consistency(gf, st)
    (C.OUT / "consistency_wp2.json").write_text(json.dumps(cons, indent=2), encoding="utf-8")
    print(json.dumps(cons, indent=2))
    print(xo.to_string(index=False))
    stores = st[st.family.isin(C.FAMILIES)]
    print("ratio_CRF range over all stores and horizons:", stores.ratio_CRF.min(), stores.ratio_CRF.max())
    bad = max(v for k, v in cons.items() if k.endswith("max_rel"))
    return 0 if bad < 5e-6 else 1


if __name__ == "__main__":
    sys.exit(main())
