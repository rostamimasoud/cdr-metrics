"""WP10 step 1: Monte Carlo distribution of the metric-specific least-cost portfolios.

512 joint draws (wp10.PARAMS: the seven climate and durability parameters of the baseline uncertainty analysis
plus the four AR6 cost ranges; scrambled Sobol, seed 11). In every draw and for every metric and TH,
with caps: coverage (largest attainable fraction of B_E,m), and where it is >= 1 the least cost
and the deployment (closed form, wp10.closed_form; the optimisation is re-solved per draw).
Unattainable draws are counted, as failed solves are counted in the baseline uncertainty
analysis. Without caps the cost is not reported: the AR6 lower bound of 0 for
soil carbon and afforestation makes a measure nearly free in some draws, and its uncapped
deployment is then unbounded.

Outputs (results/): mc_draws.csv (one row per draw, metric, TH), mc_summary.csv, mc_values.csv.gz
(parameter values), mc_meta.json.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

import wp10 as W
from rpwork import perturb as P
from rpwork import solvers as S


def central():
    """Least cost of the unperturbed case (WP6 capped optima), same code path."""
    out = {}
    ms, b, B = W.evaluate(np.ones(len(W.PARAMS)))
    caps = S.caps_of(ms)
    for (m, h), bb in b.items():
        a = W.closed_form(ms, bb, B[(m, h)], caps)
        out[(m, h)] = (W.coverage(bb, B[(m, h)], caps), np.nan if a is None else S.total_cost(ms, a))
    return out


def main() -> int:
    t0 = time.time()
    vals = P.draw(W.PARAMS, W.N_MC, W.SEED_MC)
    rows = []
    for k, v in enumerate(vals):
        ms, b, B = W.evaluate(v)
        caps = S.caps_of(ms)
        for (m, h), bb in b.items():
            cov = W.coverage(bb, B[(m, h)], caps)
            a = W.closed_form(ms, bb, B[(m, h)], caps)
            r = dict(draw=k, metric=m, horizon_yr=h, B_E=B[(m, h)], coverage=cov, attainable=a is not None,
                     cost_bn_usd=np.nan if a is None else S.total_cost(ms, a) / 1e9)
            for n, x in zip(W.NAMES, a if a is not None else np.full(len(W.NAMES), np.nan)):
                r[f"alpha_{n}_Mt"] = x / 1e9
            rows.append(r)
        if k % 64 == 63:
            print(f"  {k + 1} draws ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(W.OUT / "mc_draws.csv", index=False)
    pd.DataFrame(vals, columns=[p.name for p in W.PARAMS]).to_csv(W.OUT / "mc_values.csv.gz", index=False)
    cen = central()
    srows = []
    for (m, h), g in df.groupby(["metric", "horizon_yr"]):
        ok = g[g.attainable]
        c = ok.cost_bn_usd
        cc, cost0 = cen[(m, h)]
        r = dict(metric=m, horizon_yr=h, n=len(g), share_unattainable=float(1 - g.attainable.mean()),
                 coverage_central=cc, coverage_p05=float(g.coverage.quantile(0.05)),
                 coverage_p50=float(g.coverage.quantile(0.5)), coverage_p95=float(g.coverage.quantile(0.95)),
                 cost_central_bn_usd=cost0 / 1e9)
        if len(ok):
            r.update(cost_p05_bn_usd=float(c.quantile(0.05)), cost_p50_bn_usd=float(c.quantile(0.5)),
                     cost_p95_bn_usd=float(c.quantile(0.95)), cost_mean_bn_usd=float(c.mean()),
                     cost_rel_range=float((c.quantile(0.95) - c.quantile(0.05)) / c.quantile(0.5)),
                     median_over_central=float(c.quantile(0.5) / (cost0 / 1e9)) if np.isfinite(cost0) else np.nan)
            for n in W.NAMES:
                x = ok[f"alpha_{n}_Mt"]
                r[f"alpha_{n}_p05_Mt"], r[f"alpha_{n}_p50_Mt"], r[f"alpha_{n}_p95_Mt"] = (
                    float(x.quantile(0.05)), float(x.quantile(0.5)), float(x.quantile(0.95)))
        srows.append(r)
    sm = pd.DataFrame(srows)
    sm.to_csv(W.OUT / "mc_summary.csv", index=False)
    W.write_json(W.OUT / "mc_meta.json", dict(n=W.N_MC, seed=W.SEED_MC, params=[p.name for p in W.PARAMS],
                                              seconds=time.time() - t0))
    cols = ["metric", "horizon_yr", "share_unattainable", "coverage_p05", "coverage_p50", "cost_central_bn_usd",
            "cost_p05_bn_usd", "cost_p50_bn_usd", "cost_p95_bn_usd", "median_over_central"]
    print(sm[cols].round(3).to_string())
    print("montecarlo done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
