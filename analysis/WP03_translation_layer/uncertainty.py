"""WP3 step 3: uncertainty of the translated values (Methods).

Uses the WP2 draws: the same parameter set (WP02 params.atlas_specs), sampler,
seed and number of draws, so every draw perturbs the climate model, every gas
and every store exactly as in the atlas. That the draws are the same is checked:
the 5/50/95 % quantiles of the exact compensation ratio must reproduce the WP2
atlas columns kappa_p05/p50/p95.

Per draw and cell (gas s, measure i, TH):
  alpha_GWP = GWP_s D_{i,CT},  alpha_GTP = GTP_s D_{i,CT}      (Definition 3)
  alpha_CRF = GWP_s D_{i,CRF}, alpha_dT  = GTP_s D_{i,dT}      (Remark)
and per gas eps^GWP_s, eps^GTP_s (Corollary 1), per measure D_{i,m}/D_{i,CT}.
Undefined values (b_{i,m} <= 0, or an afforestation store that cannot reach the
perturbed storage time) are left out of the quantiles and counted, as upstream
fig4_uncertainty.py keeps only the successful draws (good = mc[mc["success"]])
and WP2 leaves out draws with b_i <= 0. The quantiles
are therefore conditional: "among the draws in which the store still cools at TH
under that metric". The left-out draws are the ones in which the store has
already turned to net warming, i.e. the upper tail of D_{i,dT}, so near the dT
crossover the conditional p95 is lower than an unconditional one would be; the
number left out is reported in n_undefined_dT and must be read with it.
A cell can have dT quantiles although its central value is undefined (most draws
store longer than the central store, see below), and vice versa.
Central value and median differ: the central value has every factor at 1, while
the durability factor U[0.5, 2] has median 1.25, so the median store lasts longer
than the central one and its storage factor is smaller.
The share of undefined draws recomputed here must equal share_undefined_dT of
storage_by_metric.csv (dT_share.py, same draws).
For H2: p_storage_exceeds_<m> = share of the draws in which
|D_{i,m}/D_{i,CT} - 1| > |eps^M_s| with (m, M) = (CRF, GWP), (dT, GTP); draws in
which D_{i,dT} is undefined are counted separately (n_undefined_dT).

Outputs in results/: translated_quantiles.csv.gz, gas_error_quantiles.csv,
storage_ratio_quantiles.csv, uncertainty_meta.json
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

import wp3 as C
from rpwork import translation as T
from rpwork.gases import atlas_model, load_gases

Q = (0.05, 0.5, 0.95)
_G = {}


def _init():
    gases = load_gases()
    _G["gases"] = gases
    _G["model"] = atlas_model(gases)
    _G["specs"] = C.P2.atlas_specs(gases)


def _one(row):
    v = C.P2.values_from_unit(_G["specs"], row)
    m = C.P2.perturbed_model(_G["model"], _G["specs"], v)
    dur, H = v["durability"], C.TH
    gas = np.array([[m.agwp(g.key, H), m.agtp(g.key, H), m.iagtp(g.key, H)] for g in _G["gases"]])  # G x 3 x H
    cell = []
    for fam, tb in C.cells():
        iv = C.measure(fam, tb, dur)
        if iv is None:
            cell.append(np.full((3, len(H)), np.nan))
        else:
            b = T.credits(m, iv, H)
            cell.append(np.array([b[k] for k in C.METRICS]))
    return gas, np.array(cell)                                                       # C x 3 x H


def nanq(x, qs=Q):
    """Quantiles along axis 0 ignoring NaN, linear interpolation (as numpy.nanquantile)."""
    s = np.sort(x, axis=0)
    n = np.sum(~np.isnan(x), axis=0)
    out = []
    for q in qs:
        pos = q * np.maximum(n - 1, 0)
        lo = np.floor(pos).astype(int)
        hi = np.minimum(lo + 1, np.maximum(n - 1, 0))
        w = pos - lo
        a = np.take_along_axis(s, lo[None], 0)[0]
        b = np.take_along_axis(s, hi[None], 0)[0]
        out.append(np.where(n > 0, a + w * (b - a), np.nan))
    return out


def main() -> int:
    # nanmean of cells whose draws are all undefined (dT before the crossover) is NaN by design
    warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
    t0 = time.time()
    gases = load_gases()
    keys = [g.key for g in gases]
    specs = C.P2.atlas_specs(gases)
    u = C.P2.unit_draws(specs, C.A2.N_DRAWS, C.A2.SEED)
    with Pool(4, initializer=_init) as pool:
        res = pool.map(_one, list(u), chunksize=8)
    gas = np.stack([r[0] for r in res])            # n x G x 3 x H  (AGWP, AGTP, iAGTP)
    cell = np.stack([r[1] for r in res])           # n x C x 3 x H  (b_CRF, b_dT, b_CT)
    t_draw = time.time() - t0
    ico2 = keys.index("CO2")
    psi = {"CRF": gas[:, ico2, 0], "dT": gas[:, ico2, 1], "CT": gas[:, ico2, 2]}       # n x H
    gwp = gas[:, :, 0] / psi["CRF"][:, None]
    gtp = gas[:, :, 1] / psi["dT"][:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        igtp = gas[:, :, 2] / psi["CT"][:, None]
        eps = {"GWP": gwp / igtp - 1, "GTP": gtp / igtp - 1}                          # n x G x H
        D = {}
        for j, k in enumerate(C.METRICS):
            b = cell[:, :, j]
            D[k] = np.where(b > 0, psi[k][:, None] / np.where(b > 0, b, 1.0), np.nan)  # n x C x H
    cl = C.cells()
    n_undef_dT = np.sum(np.isnan(D["dT"]) & ~np.isnan(D["CT"]), axis=0)               # C x H
    n_counted = np.sum(~np.isnan(D["CT"]), axis=0)
    # same draws as dT_share.py: the share of undefined draws must match the central table
    st = pd.read_csv(C.OUT / "storage_by_metric.csv")
    assert list(st.family[::len(C.TH)]) == [f for f, _ in cl] and np.allclose(st.horizon_yr[:len(C.TH)], C.TH)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(n_counted > 0, n_undef_dT / n_counted, np.nan)
    share_t = st.share_undefined_dT.to_numpy().reshape(len(cl), len(C.TH))
    share_check = float(np.nanmax(np.abs(share - share_t)))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = {"CRF": D["CRF"] / D["CT"], "dT": D["dT"] / D["CT"]}

    # per gas: translation error
    rows = []
    qe = {M: nanq(eps[M]) for M in eps}
    for gi, k in enumerate(keys):
        for hi, h in enumerate(C.TH):
            rows.append(dict(gas=k, horizon_yr=h, **{f"eps_{M}_p{int(100 * q):02d}": qe[M][j][gi, hi]
                                                     for M in eps for j, q in enumerate(Q)}))
    pd.DataFrame(rows).to_csv(C.OUT / "gas_error_quantiles.csv", index=False, float_format="%.6g")

    # per measure: storage-factor ratio
    rows = []
    qr = {k: nanq(ratio[k]) for k in ratio}
    for ci, (fam, tb) in enumerate(cl):
        for hi, h in enumerate(C.TH):
            r = dict(family=fam, tau_bar_yr=tb, horizon_yr=h, n_undefined_dT=int(n_undef_dT[ci, hi]))
            r.update({f"ratio_{k}_p{int(100 * q):02d}": qr[k][j][ci, hi] for k in ratio for j, q in enumerate(Q)})
            rows.append(r)
    pd.DataFrame(rows).to_csv(C.OUT / "storage_ratio_quantiles.csv", index=False, float_format="%.6g")

    # per gas x measure: translated values
    frames, check = [], []
    names = ("alpha", "alpha_GWP", "alpha_GTP", "alpha_CRF", "alpha_dT")
    for gi, k in enumerate(keys):
        with np.errstate(divide="ignore", invalid="ignore"):
            arr = dict(alpha=gas[:, gi, 2][:, None] / np.where(cell[:, :, 2] > 0, cell[:, :, 2], np.nan),
                       alpha_GWP=gwp[:, gi][:, None] * D["CT"], alpha_GTP=gtp[:, gi][:, None] * D["CT"],
                       alpha_CRF=gwp[:, gi][:, None] * D["CRF"], alpha_dT=gtp[:, gi][:, None] * D["dT"])
            # H2 per draw: share of the draws with |D_m/D_CT - 1| > |eps^M_s|, among the
            # draws in which D_m is defined (undefined draws left out, counted in n_undefined_dT)
            st_err = {m_: np.abs(ratio[m_] - 1) for m_ in ratio}
            p_ex = {m_: np.nanmean(np.where(np.isnan(st_err[m_]), np.nan,
                                            st_err[m_] > np.abs(eps[M_][:, gi])[:, None]), axis=0)
                    for m_, M_ in C.PAIRS}
        qs = {nm: nanq(arr[nm]) for nm in names}
        d = {"gas": np.repeat(k, len(cl) * len(C.TH)),
             "family": np.repeat([f for f, _ in cl], len(C.TH)),
             "tau_bar_yr": np.repeat([t for _, t in cl], len(C.TH)),
             "horizon_yr": np.tile(C.TH, len(cl))}
        for nm in names:
            for j, q in enumerate(Q):
                d[f"{nm}_p{int(100 * q):02d}"] = qs[nm][j].ravel()
        for m_ in p_ex:
            d[f"p_storage_exceeds_{m_}"] = p_ex[m_].ravel()
        frames.append(pd.DataFrame(d))
    tq = pd.concat(frames, ignore_index=True)
    tq["n_undefined_dT"] = np.tile(n_undef_dT.ravel(), len(keys))

    # check: same draws as the WP2 atlas
    at = pd.read_csv(C.A2.OUT / "atlas.csv.gz")
    key = lambda df: df.assign(tau_key=df.tau_bar_yr.map(lambda v: float(f"{v:.6g}")))
    x = key(tq[tq.family.isin(["Permanent removal"] + C.FAMILIES)]).merge(
        key(at)[["gas", "family", "tau_key", "horizon_yr", "kappa_p05", "kappa_p50", "kappa_p95"]],
        on=["gas", "family", "tau_key", "horizon_yr"], validate="1:1")
    same = {q: float(np.nanmax(np.abs(x[f"alpha_{q}"] / x[f"kappa_{q}"] - 1))) for q in ("p05", "p50", "p95")}
    tq.drop(columns=["alpha_p05", "alpha_p50", "alpha_p95"]).to_csv(
        C.OUT / "translated_quantiles.csv.gz", index=False, float_format="%.5g")
    meta = dict(n_draws=int(gas.shape[0]), seed=int(C.A2.SEED), parameters=C.P2.describe(specs),
                rows=len(tq), same_draws_as_wp2_max_rel=same, compared_rows=len(x),
                dT_share_undefined_vs_tables_max_abs=share_check,
                seconds_draws=round(t_draw, 1), seconds_total=round(time.time() - t0, 1))
    (C.OUT / "uncertainty_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "parameters"}, indent=2))
    return 0 if max(same.values()) < 1e-4 and share_check < 1e-7 else 1   # CSV carries 8 figures


if __name__ == "__main__":
    sys.exit(main())
