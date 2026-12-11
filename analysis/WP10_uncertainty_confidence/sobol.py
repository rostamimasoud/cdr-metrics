"""WP10 step 3: Sobol attribution per metric.

Outputs per metric m at TH in wp10.SOBOL_TH, with caps:
  * least cost (share of variance in least-cost outlay), only where every
    evaluation is attainable (an unattainable draw has no cost);
  * coverage, the largest attainable fraction of B_E,m (defined in every draw, so it also covers
    endpoint temperature at 100 yr).
Parameters wp10.PARAMS (11: seven climate and durability, four AR6 costs). Saltelli estimator of
cipo.uncertainty.sobol_indices (centred first-order, Jansen total-order, same Sobol sampling with
seed 23), evaluated for all outputs at once: one model evaluation per sample point serves every
metric and horizon. n_base 128 (baseline) and 320 (convergence); checks.py confirms the
vectorised estimator equals cipo.uncertainty.sobol_indices on one output.

Outputs (results/): sobol.csv (one row per n_base, output, parameter), sobol_meta.json.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import qmc

import wp10 as W
from rpwork import metrics as Mt
from rpwork import perturb as P
from rpwork import solvers as S

OUTPUTS = [(m, h, q) for h in W.SOBOL_TH for m in W.METRICS for q in ("cost", "coverage")]


def outputs(values) -> np.ndarray:
    cm, ms = P.apply(W.CASE.model, W.CASE.measures, W.PARAMS, values)
    caps = S.caps_of(ms)
    out = []
    cache = {}
    for m, h, q in OUTPUTS:
        if (m, h) not in cache:
            b = np.array([Mt.credit(cm, iv, m, h) for iv in ms])
            B = float(Mt.target(cm, W.CASE.pathway, m, h))
            a = W.closed_form(ms, b, B, caps)
            cache[(m, h)] = (W.coverage(b, B, caps), np.nan if a is None else S.total_cost(ms, a))
        cov, cost = cache[(m, h)]
        out.append(cost if q == "cost" else cov)
    return np.array(out)


def saltelli(fn, params, n_base: int, seed: int):
    """cipo.uncertainty.sobol_indices for a vector output: returns (S1, ST) arrays (outputs x d)."""
    d = len(params)
    u = qmc.Sobol(d=2 * d, scramble=True, seed=seed).random(n_base)
    ua, ub = u[:, :d], u[:, d:]

    def to_values(rows):
        out = np.empty_like(rows)
        for j, p in enumerate(params):
            out[:, j] = p.sample(rows[:, j])
        return out
    va, vb = to_values(ua), to_values(ub)
    ya = np.array([fn(v) for v in va])
    yb = np.array([fn(v) for v in vb])
    both = np.vstack([ya, yb])
    var = np.var(both, axis=0, ddof=1)
    mu = np.mean(both, axis=0)
    ca, cb = ya - mu, yb - mu
    S1, ST = np.empty((ya.shape[1], d)), np.empty((ya.shape[1], d))
    for j in range(d):
        vab = va.copy()
        vab[:, j] = vb[:, j]
        cab = np.array([fn(v) for v in vab]) - mu
        S1[:, j] = np.mean(cb * (cab - ca), axis=0) / var
        ST[:, j] = np.mean((ca - cab) ** 2, axis=0) / (2.0 * var)
    return S1, ST, var, n_base * (d + 2)


def main() -> int:
    t0 = time.time()
    rows, meta = [], {}
    for nb in W.N_SOBOL:
        S1, ST, var, nev = saltelli(outputs, W.PARAMS, nb, W.SEED_SOBOL)
        for o, (m, h, q) in enumerate(OUTPUTS):
            ok = bool(np.isfinite(var[o]) and var[o] > 0)
            for j, p in enumerate(W.PARAMS):
                rows.append(dict(n_base=nb, metric=m, horizon_yr=h, output=q, parameter=p.name, kind=p.kind,
                                 defined=ok, S1=S1[o, j] if ok else np.nan, ST=ST[o, j] if ok else np.nan,
                                 interaction=(ST[o, j] - S1[o, j]) if ok else np.nan))
        meta[str(nb)] = dict(n_evaluations=nev, seconds=time.time() - t0)
        print(f"  n_base {nb} done ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(W.OUT / "sobol.csv", index=False)
    a, b = (df[df.n_base == n].set_index(["metric", "horizon_yr", "output", "parameter"]).ST for n in W.N_SOBOL)
    meta["max_abs_ST_change"] = float((a - b).abs().max())
    W.write_json(W.OUT / "sobol_meta.json", meta)
    top = df[(df.n_base == W.N_SOBOL[-1]) & df.defined].sort_values("ST", ascending=False)
    print(top.groupby(["metric", "horizon_yr", "output"]).head(3)[["metric", "horizon_yr", "output", "parameter", "S1", "ST"]]
          .round(3).sort_values(["horizon_yr", "metric", "output", "ST"], ascending=[True, True, True, False]).to_string())
    print(df[~df.defined][["n_base", "metric", "horizon_yr", "output"]].drop_duplicates().to_string())
    print(meta)
    print("sobol done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
