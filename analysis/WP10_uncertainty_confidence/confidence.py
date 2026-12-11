"""WP10 step 2: metric-specific and metric-robust confidence ceilings (guaranteed-neutrality
constraint, eq. 38).

Moments: per metric m and TH, mean mu_m and covariance Sigma_m of the credit vector and mean and
variance of B_E,m over the upstream 256-draw moment sample (wp10: seven climate and durability
parameters, seed 31; costs do not enter b or B_E).

Per metric m and TH:
  * covariance limit eta_cov,m = kappa_max^2 / (1 + kappa_max^2), kappa_max = max_{d>=0}
    mu'd / sqrt(d' Sigma d) (upstream confidence-ceiling equation; no caps, no sigma_E);
  * attainable ceiling eta_max,m with caps and sigma_E (including the capacity ceilings
    and the uncertainty in the pathway warming), by bisection on the existence of a guaranteed
    portfolio; NaN where even neutrality in expectation is not attainable within caps;
  * guaranteed least cost at kappa = 0 (neutrality in expectation, the premium reference) and at
    the upstream confidence levels (wp10.CONFIDENCES), with caps; premium = C(eta) / C(kappa = 0) - 1.
Metric-robust (all three eq. 38 rows at once): covariance limit at every TH (no caps)
and, with caps, the attainable ceiling and the guaranteed cost at 20 and 50 yr (the
simultaneous-compliance problem with caps is solved only there).

Outputs (results/): confidence.csv (one row per metric or "all three" and TH), premium.csv (cost
against eta), robust_alpha.csv (deployments at kappa = 0 and at the highest attainable level of
CONFIDENCES), moments.npz, confidence_meta.json.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

import wp10 as W
from rpwork import perturb as P
from rpwork import solvers as S


def moments():
    vals = P.draw(W.CLIMATE_PARAMS, W.N_MOM, W.SEED_MOM)
    b = {k: [] for k in [(m, h) for m in W.METRICS for h in W.HORIZONS]}
    B = {k: [] for k in b}
    for v in vals:
        _, bb, BB = W.evaluate(v, W.CLIMATE_PARAMS)
        for k in b:
            b[k].append(bb[k])
            B[k].append(BB[k])
    out = {}
    for k in b:
        x, y = np.array(b[k]), np.array(B[k])
        out[k] = (x.mean(0), np.cov(x, rowvar=False), float(y.mean()), float(y.var(ddof=1)))
    return out


def solve_levels(R, label, h, caps, rows_out, alpha_out, eta_cap):
    ref = R.min_cost(0.0)
    worst = ref["kkt"] if ref["feasible"] else 0.0
    if not ref["feasible"]:
        return worst
    rows_out.append(dict(rows=label, horizon_yr=h, eta=0.0, kappa=0.0, cost_bn_usd=ref["cost"] / 1e9, premium=0.0,
                         kkt=ref["kkt"]))
    alpha_out.append(dict(rows=label, horizon_yr=h, level="expectation", eta=0.0,
                          **{f"alpha_{n}_Mt": a / 1e9 for n, a in zip(W.NAMES, ref["alpha"])}))
    top = None
    for eta in W.CONFIDENCES:
        if not (np.isfinite(eta_cap) and eta <= eta_cap):
            continue
        r = R.min_cost(W.kappa(eta), x0=None)
        if not r["feasible"]:
            continue
        worst = max(worst, r["kkt"])
        rows_out.append(dict(rows=label, horizon_yr=h, eta=eta, kappa=W.kappa(eta), cost_bn_usd=r["cost"] / 1e9,
                             premium=r["cost"] / ref["cost"] - 1.0, kkt=r["kkt"]))
        top = (eta, r)
    if top is not None:
        alpha_out.append(dict(rows=label, horizon_yr=h, level="highest", eta=top[0],
                              **{f"alpha_{n}_Mt": a / 1e9 for n, a in zip(W.NAMES, top[1]["alpha"])}))
    return worst


def main() -> int:
    t0 = time.time()
    mom = moments()
    np.savez(W.OUT / "moments.npz", **{f"{m}_{h:g}_{q}": v for (m, h), t in mom.items()
                                        for q, v in zip(("mu", "Sigma", "BE", "varBE"), t)})
    print(f"  moments ({time.time() - t0:.0f} s)", flush=True)
    caps = S.caps_of(W.measures(True))
    ms = W.measures(True)
    crow, prow, arow = [], [], []
    worst = 0.0
    for h in W.HORIZONS:
        for m in W.METRICS:
            rows = [mom[(m, h)]]
            mu, Sg, BE, vB = rows[0]
            km, d = W.kappa_max(rows)
            R = W.Robust(ms, rows, caps)
            e_cap = W.eta_max_capped(R, km)
            rel_sd = np.sqrt(np.diag(Sg)) / np.where(mu != 0, np.abs(mu), np.nan)
            crow.append(dict(rows=m, horizon_yr=h, eta_cov=W.eta_of(km), kappa_max=km, eta_max_capped=e_cap,
                             BE_rel_sd=float(np.sqrt(vB) / BE),
                             **{f"d_{n}": x for n, x in zip(W.NAMES, d)},
                             **{f"b_rel_sd_{n}": x for n, x in zip(W.NAMES, rel_sd)}))
            worst = max(worst, solve_levels(R, m, h, caps, prow, arow, e_cap))
        rows = [mom[(m, h)] for m in W.METRICS]
        km, d = W.kappa_max(rows)
        r = dict(rows="all three", horizon_yr=h, eta_cov=W.eta_of(km), kappa_max=km,
                 **{f"d_{n}": x for n, x in zip(W.NAMES, d)})
        if h in W.JOINT_CAPPED_TH:
            R = W.Robust(ms, rows, caps)
            r["eta_max_capped"] = W.eta_max_capped(R, km)
            worst = max(worst, solve_levels(R, "all three", h, caps, prow, arow, r["eta_max_capped"]))
        crow.append(r)
        print(f"  TH {h:5.0f} done ({time.time() - t0:.0f} s)", flush=True)
    cf, pf, af = pd.DataFrame(crow), pd.DataFrame(prow), pd.DataFrame(arow)
    cf.to_csv(W.OUT / "confidence.csv", index=False)
    pf.to_csv(W.OUT / "premium.csv", index=False)
    af.to_csv(W.OUT / "robust_alpha.csv", index=False)
    W.write_json(W.OUT / "confidence_meta.json", dict(max_kkt=worst, n_moments=W.N_MOM, seed=W.SEED_MOM,
                                                      seconds=time.time() - t0))
    print(cf.pivot_table(index="horizon_yr", columns="rows", values=["eta_cov", "eta_max_capped"]).round(4).to_string())
    print(pf.pivot_table(index=["rows", "horizon_yr"], columns="eta", values="premium").round(3).to_string())
    print(f"  max KKT {worst:.1e}")
    print("confidence done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
