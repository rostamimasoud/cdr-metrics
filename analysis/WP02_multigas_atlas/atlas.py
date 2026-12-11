"""WP2 step 3-4: the multi-gas compensation-ratio atlas with uncertainty.

kappa(i, s, TH) = iAGTP_s(TH) / b_i(TH) = iGTP_s(TH) * D_i(TH)   (exact factorisation theorem)

Axes
  gases    CO2, CH4 non-fossil / fossil / gas only, N2O, 246 halogenated
           species of AR6 Table 7.SM.7 (rpwork.gases);
  measures permanent removal, and four storage families parameterised by mean
           storage time (upstream scenarios.FAMILIES; afforestation with
           tau_growth = 28 yr matched by _afforestation_for);
  tau_bar  1-1000 yr, 61 log points;
  TH       20, 30, 50, 75, 100, 150, 200, 300, 500 yr (+ fine grid of 41 log
           points, factor tables only, for contour figures).
Species removal (kg of a removed gas per kg of emitted gas) is a separate table.

All factors are evaluated in closed form, as in the reference implementation
(the upstream cipo model) and in the Methods. The official AR6 0.1-yr carbon-cycle
scheme is used only in tier1_validation.py, to check the inputs against the AR6
code; its step error (66-90 % of the carbon-cycle term) is why closed-form GWP500
differs from the published values by up to 2.9 %.

Quantiles: draws with b_i <= 0 (the store has turned to net warming by TH) are
left out, as upstream fig4_uncertainty.py keeps only successful draws; their
number is reported in draws_b_nonpositive, and the quantiles are conditional on
b_i > 0. The central value (all factors at 1) is not the median: the durability
factor U[0.5, 2] has median 1.25, so the median store lasts longer than the
central one (the baseline study likewise reports a central estimate and
5/95 % percentiles).

Uncertainty (see params.py for sources): 512 scrambled-Sobol draws; each draw
perturbs the climate model once (all gases) and rebuilds every store with its
mean storage time scaled by a durability factor, so all cells come from the
same draws. Reported: central value and 5/50/95 % quantiles, also with the
durability factor held at 1 (*_fixed_durability: gas and climate parameters only).

Outputs in results/: gas_factors.csv, gas_factors_fine.csv.gz,
storage_factors.csv, storage_factors_fine.csv.gz, atlas.csv.gz,
species_removal.csv, atlas_draws_meta.json
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import params as P
import scenarios as sc  # WP1/upstream/scripts (read-only)
from cipo.profiles import PermanentRemoval
from rpwork.gases import atlas_model, load_gases

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
TH = np.array([20.0, 30.0, 50.0, 75.0, 100.0, 150.0, 200.0, 300.0, 500.0])
TH_FINE = np.geomspace(20.0, 500.0, 41)
TAU_BAR = np.geomspace(1.0, 1000.0, 61)
FAMILIES = list(sc.FAMILIES)            # Exponential release, Delayed pulse, Constant-rate release, Afforestation
# Species-removal table: removed gas. Only direct methane removal, as in the
# reference implementation (upstream scenarios.py: SpeciesRemoval(species="CH4"),
# "Methane removal") and the agricultural case; credited with the gas-only
# methane response (Methods). N2O removal is not included:
# it exists only as concept proposals (de Richter et al. 2016,
# photocatalysis), with no measured removal, and no later work package uses it.
REMOVED = ("CH4_gas",)
N_DRAWS, SEED = 512, 2026

_G = {}                                  # worker globals


def measure(family: str, tau_bar: float):
    return sc.FAMILIES[family](float(tau_bar))


def cells():
    """(family, tau_bar) pairs; permanent removal first."""
    return [("Permanent removal", np.nan)] + [(f, t) for f in FAMILIES for t in TAU_BAR]


def cooling(model, family, tau_bar, horizons):
    if family == "Permanent removal":
        return PermanentRemoval().cooling(model, horizons)
    iv = measure(family, tau_bar)
    if np.isnan(getattr(iv, "tau_disturbance", 0.0)):
        return np.full(len(horizons), np.nan)       # afforestation cannot reach this mean storage
    return iv.cooling(model, horizons)


def central():
    gases = load_gases()
    m = atlas_model(gases)
    keys = [g.key for g in gases]
    gas_rows, fine_g = [], []
    for g in gases:
        ia = m.iagtp(g.key, TH)
        ia_co2 = m.iagtp("CO2", TH)
        gas_rows += [dict(gas=g.key, name=g.name, category=g.category, lifetime_yr=g.lifetime,
                          horizon_yr=h, iAGTP=a, iGTP=a / c, GWP=float(m.gwp(g.key, h)),
                          GTP=float(m.gtp(g.key, h)))
                     for h, a, c in zip(TH, ia, ia_co2)]
        fine_g += [dict(gas=g.key, horizon_yr=h, iGTP=v)
                   for h, v in zip(TH_FINE, m.iagtp(g.key, TH_FINE) / m.iagtp("CO2", TH_FINE))]
    st_rows, fine_s = [], []
    psi, psi_f = m.iagtp("CO2", TH), m.iagtp("CO2", TH_FINE)
    for fam, tb in cells():
        b, bf = cooling(m, fam, tb, TH), cooling(m, fam, tb, TH_FINE)
        st_rows += [dict(family=fam, tau_bar_yr=tb, horizon_yr=h, b=v, D=p / v if v > 0 else np.nan,
                         b_nonpositive=bool(v <= 0)) for h, v, p in zip(TH, b, psi)]
        fine_s += [dict(family=fam, tau_bar_yr=tb, horizon_yr=h, D=p / v if v > 0 else np.nan)
                   for h, v, p in zip(TH_FINE, bf, psi_f)]
    return keys, pd.DataFrame(gas_rows), pd.DataFrame(fine_g), pd.DataFrame(st_rows), pd.DataFrame(fine_s)


def _init():
    gases = load_gases()
    _G["gases"] = gases
    _G["model"] = atlas_model(gases)
    _G["specs"] = P.atlas_specs(gases)


def _one(row):
    """iAGTP of every gas (G x H) and cooling of every cell (C x H) for one draw."""
    vals = P.values_from_unit(_G["specs"], row)
    m = P.perturbed_model(_G["model"], _G["specs"], vals)
    dur = vals["durability"]
    ia = np.array([m.iagtp(g.key, TH) for g in _G["gases"]])
    b = np.array([cooling(m, fam, tb * dur if fam != "Permanent removal" else tb, TH)
                  for fam, tb in cells()])
    b_nd = np.array([cooling(m, fam, tb, TH) for fam, tb in cells()])   # durability fixed at 1
    return ia, b, b_nd


def draws(n=N_DRAWS, seed=SEED, workers=4):
    specs = P.atlas_specs(load_gases())
    u = P.unit_draws(specs, n, seed)
    with Pool(workers, initializer=_init) as pool:
        res = pool.map(_one, list(u), chunksize=8)
    ia = np.stack([r[0] for r in res])          # n x G x H
    b = np.stack([r[1] for r in res])           # n x C x H
    b_nd = np.stack([r[2] for r in res])
    return ia, b, b_nd, specs


def quantiles(ia, b, keys, suffix=""):
    """5/50/95 % of kappa = iAGTP_s / b_i for every gas, cell, horizon."""
    C = b.shape[1]
    cl = cells()
    out = []
    bad = b <= 0
    bb = np.where(bad, np.nan, b)
    for gi, gas in enumerate(keys):
        k = ia[:, gi, None, :] / bb                       # n x C x H
        q = np.nanquantile(k, [0.05, 0.5, 0.95], axis=0)  # 3 x C x H
        nbad = bad.sum(0)
        for ci in range(C):
            fam, tb = cl[ci]
            for hi, h in enumerate(TH):
                out.append((gas, fam, tb, h, q[0, ci, hi], q[1, ci, hi], q[2, ci, hi], int(nbad[ci, hi])))
    cols = [f"kappa_p05{suffix}", f"kappa_p50{suffix}", f"kappa_p95{suffix}", f"draws_b_nonpositive{suffix}"]
    return pd.DataFrame(out, columns=["gas", "family", "tau_bar_yr", "horizon_yr"] + cols)


def species_removal(model, keys, ia, keys_index):
    rows = []
    for r in REMOVED:
        ia_r = model.iagtp(r, TH)
        ri = keys_index[r]
        for gi, s in enumerate(keys):
            k_draw = ia[:, gi, :] / ia[:, ri, :]
            q = np.quantile(k_draw, [0.05, 0.5, 0.95], axis=0)
            ia_s = model.iagtp(s, TH)
            rows += [dict(removed=r, gas=s, horizon_yr=h, kappa=float(a / c),
                          kappa_p05=q[0, j], kappa_p50=q[1, j], kappa_p95=q[2, j])
                     for j, (h, a, c) in enumerate(zip(TH, ia_s, ia_r))]
    return pd.DataFrame(rows)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    keys, gf, gff, sf, sff = central()
    gf.to_csv(OUT / "gas_factors.csv", index=False, float_format="%.6g")
    gff.to_csv(OUT / "gas_factors_fine.csv.gz", index=False, float_format="%.6g")
    sf.to_csv(OUT / "storage_factors.csv", index=False, float_format="%.6g")
    sff.to_csv(OUT / "storage_factors_fine.csv.gz", index=False, float_format="%.6g")
    print(f"central factors: {len(keys)} gases, {len(cells())} cells, {time.time() - t0:.1f} s", flush=True)

    t1 = time.time()
    ia, b, b_nd, specs = draws()
    print(f"draws: {ia.shape[0]} in {time.time() - t1:.1f} s", flush=True)
    q = quantiles(ia, b, keys)
    q_nd = quantiles(ia, b_nd, keys, "_fixed_durability").drop(columns="draws_b_nonpositive_fixed_durability")
    q = q.merge(q_nd, on=["gas", "family", "tau_bar_yr", "horizon_yr"], validate="1:1")
    # central kappa = iGTP * D
    a = gf[["gas", "horizon_yr", "iGTP"]].merge(sf[["family", "tau_bar_yr", "horizon_yr", "D"]],
                                                 on="horizon_yr")
    a["kappa"] = a.iGTP * a.D
    a = a.drop(columns=["iGTP", "D"])
    atlas = a.merge(q, on=["gas", "family", "tau_bar_yr", "horizon_yr"], how="left", validate="1:1")
    atlas = atlas[["gas", "family", "tau_bar_yr", "horizon_yr", "kappa", "kappa_p05", "kappa_p50",
                   "kappa_p95", "kappa_p05_fixed_durability", "kappa_p50_fixed_durability",
                   "kappa_p95_fixed_durability", "draws_b_nonpositive"]]
    atlas.to_csv(OUT / "atlas.csv.gz", index=False, float_format="%.6g")
    model = atlas_model()
    sr = species_removal(model, keys, ia, {k: i for i, k in enumerate(keys)})
    sr.to_csv(OUT / "species_removal.csv", index=False, float_format="%.6g")
    meta = dict(n_draws=int(ia.shape[0]), seed=SEED, sampler="scipy.stats.qmc.Sobol (scrambled)",
                parameters=P.describe(specs), horizons=TH.tolist(), tau_bar=TAU_BAR.tolist(),
                families=["Permanent removal"] + FAMILIES, removed_species=list(REMOVED),
                atlas_rows=len(atlas), cells_without_store=int(sf.D.isna().sum()),
                seconds=round(time.time() - t0, 1))
    (OUT / "atlas_draws_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"atlas rows {len(atlas)}, species-removal rows {len(sr)}, total {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
