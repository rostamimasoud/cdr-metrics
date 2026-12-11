"""WP2 step 4b: Sobol indices of the compensation ratio at representative cells.

Per gas, six inputs (params.py): climate sensitivity, CO2 permanent fraction,
carbon feedback strength, storage durability, and the gas's own radiative
efficiency and lifetime. Saltelli design with n_base = 512, i.e. 512 x (6 + 2)
= 4096 evaluations per gas; every evaluation yields all cells of that gas, so
the indices of all cells share one design. Estimators as in
cipo.uncertainty.sobol_indices (Saltelli et al. 2010, centred outputs).

Cells: permanent removal and first-order release with tau_bar = 25, 120, 350 yr,
TH = 20, 100, 500 yr; gases CH4 (non-fossil), N2O, HFC-32, HFC-134a, CFC-11, SF6.
Writes results/sobol_cells.csv
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

import params as P
from cipo.profiles import ExponentialRelease, PermanentRemoval
from rpwork.gases import atlas_model, load_gases

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
GASES = ["CH4", "N2O", "HFC-32", "HFC-134a", "CFC-11", "SF6"]
TAUS = [None, 25.0, 120.0, 350.0]          # None = permanent removal
TH = np.array([20.0, 100.0, 500.0])
N_BASE, SEED = 512, 23
_G = {}


def specs_for(gas):
    return list(P.CLIMATE) + [s for s in P.atlas_specs([gas]) if s.kind in ("re", "tau")]


def _init():
    gases = {g.key: g for g in load_gases()}
    _G["gases"] = gases
    _G["model"] = atlas_model(list(gases.values()))


def _eval(args):
    key, rows = args
    specs = specs_for(_G["gases"][key])
    out = []
    for u in rows:
        v = P.values_from_unit(specs, u)
        m = P.perturbed_model(_G["model"], specs, v)
        ia = m.iagtp(key, TH)
        y = []
        for tau in TAUS:
            iv = PermanentRemoval() if tau is None else ExponentialRelease(tau=tau * v["durability"])
            y.append(ia / iv.cooling(m, TH))
        out.append(np.concatenate(y))
    return np.array(out)


def main() -> int:
    gases = {g.key: g for g in load_gases()}
    jobs, layout = [], []
    for key in GASES:
        d = len(specs_for(gases[key]))
        u = qmc.Sobol(d=2 * d, scramble=True, seed=SEED).random(N_BASE)
        ua, ub = u[:, :d], u[:, d:]
        mats = [ua, ub] + [np.where(np.arange(d) == j, ub, ua) for j in range(d)]
        layout.append((key, d))
        jobs += [(key, chunk) for mat in mats for chunk in np.array_split(mat, 8)]
    with Pool(4, initializer=_init) as pool:
        res = pool.map(_eval, jobs)
    rows, pos = [], 0
    for key, d in layout:
        n_chunks = 8 * (d + 2)
        ys = [np.vstack(res[pos + 8 * k: pos + 8 * (k + 1)]) for k in range(d + 2)]
        pos += n_chunks
        ya, yb, yab = ys[0], ys[1], ys[2:]
        both = np.vstack([ya, yb])
        var, mu = both.var(0, ddof=1), both.mean(0)
        ca, cb = ya - mu, yb - mu
        specs = specs_for(gases[key])
        cells = [(t, h) for t in TAUS for h in TH]
        for j, s in enumerate(specs):
            cab = yab[j] - mu
            s1 = np.mean(cb * (cab - ca), 0) / var
            st = np.mean((ca - cab) ** 2, 0) / (2 * var)
            for c, (t, h) in enumerate(cells):
                rows.append(dict(gas=key, measure="Permanent removal" if t is None else "Exponential release",
                                 tau_bar_yr=t, horizon_yr=h, parameter=s.name.replace(f" {key}", ""),
                                 S1=s1[c], ST=st[c], cv=np.sqrt(var[c]) / mu[c],
                                 n_evaluations=N_BASE * (d + 2)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sobol_cells.csv", index=False, float_format="%.4g")
    top = (df.sort_values("ST", ascending=False).groupby(["gas", "measure", "tau_bar_yr", "horizon_yr"],
                                                         dropna=False).head(1))
    print(top[["gas", "measure", "tau_bar_yr", "horizon_yr", "parameter", "S1", "ST", "cv"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
