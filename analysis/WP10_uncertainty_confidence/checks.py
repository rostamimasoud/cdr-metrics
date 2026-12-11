"""WP10 checks (written to results/checks.json); every check must pass.

1  Eq. 38 machinery reproduces the WP01 baseline uncertainty figure (CT 100 yr, upstream moment sample): covariance limit
   0.970373, attainable ceiling 0.608489, cost at kappa = 0 1.24172 tn, at eta = 0.5 2.27771 tn, at
   eta = 0.598489 2.64694 tn (WP01 results/non_fossil/key_values.txt, figure_corrections.json), rel 1e-4.
2  The unperturbed draw (all factors 1) gives the WP6 capped optima C*_m (rel 1e-9) and coverages.
3  The vectorised Saltelli estimator equals cipo.uncertainty.sobol_indices on one output (CT 100-yr
   cost, n_base 16, seed 23), abs 1e-12.
4  Confidence: every guaranteed portfolio is feasible with KKT <= 1e-4; cost rises with eta;
   eta_max_capped <= eta_cov; the metric-robust ceiling is at most the smallest single ceiling.
5  Monte Carlo: a draw is unattainable exactly when its coverage < 1; costs of attainable draws > 0.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import wp10 as W
import sobol as SB
from cipo.uncertainty import sobol_indices
from rpwork import metrics as Mt
from rpwork import perturb as P
from rpwork import solvers as S

WP01 = dict(eta_cov=0.970373, eta_max=0.608489, c0=1.2417166973641862, c50=2.27771, c598=2.64694)


def main() -> int:
    res = {}
    # 1 -------------------------------------------------------------------
    vals = P.draw(W.CLIMATE_PARAMS, W.N_MOM, W.SEED_MOM)
    bs, Bs = [], []
    for v in vals:
        cm, ms = P.apply(W.CASE.model, W.CASE.measures, W.CLIMATE_PARAMS, v)
        bs.append([Mt.credit(cm, iv, "CT", 100.0) for iv in ms])
        Bs.append(Mt.target(cm, W.CASE.pathway, "CT", 100.0))
    bs, Bs = np.array(bs), np.array(Bs)
    row = (bs.mean(0), np.cov(bs, rowvar=False), float(Bs.mean()), float(Bs.var(ddof=1)))
    km, _ = W.kappa_max([row])
    R = W.Robust(W.measures(True), [row], S.caps_of(W.measures(True)))
    got = dict(eta_cov=W.eta_of(km), eta_max=W.eta_max_capped(R, km), c0=R.min_cost(0.0)["cost"] / 1e12,
               c50=R.min_cost(W.kappa(0.5))["cost"] / 1e12, c598=R.min_cost(W.kappa(0.598489))["cost"] / 1e12)
    dev = max(abs(got[k] / WP01[k] - 1) for k in WP01)
    res["1_wp01_fig4"] = dict(ok=bool(dev < 1e-4), max_rel_dev=dev, **got)

    # 2 -------------------------------------------------------------------
    o = pd.read_csv(W.HERE.parent / "WP06_optimal_robust_portfolios" / "results" / "optima.csv")
    o = o[(o.ch4 == "non_fossil") & (o.caps == "capped")]
    ms, b, B = W.evaluate(np.ones(len(W.PARAMS)))
    caps = S.caps_of(ms)
    worst_c, worst_cov = 0.0, 0.0
    for _, r in o.iterrows():
        k = (r.metric, float(r.horizon_yr))
        a = W.closed_form(ms, b[k], B[k], caps)
        worst_cov = max(worst_cov, abs(W.coverage(b[k], B[k], caps) / r.coverage - 1))
        if bool(r.attainable):
            worst_c = max(worst_c, abs(S.total_cost(ms, a) / (r.cost_bn_usd * 1e9) - 1))
        elif a is not None:
            worst_c = np.inf
    res["2_identity_draw"] = dict(ok=bool(worst_c < 1e-9 and worst_cov < 1e-12), max_cost_rel=worst_c,
                                  max_coverage_rel=worst_cov)

    # 3 -------------------------------------------------------------------
    j = SB.OUTPUTS.index((("CT", 100.0, "cost")))
    S1, ST, _, _ = SB.saltelli(SB.outputs, W.PARAMS, 16, W.SEED_SOBOL)
    ref = sobol_indices(lambda v: float(SB.outputs(v)[j]), W.PARAMS, n_base=16, seed=W.SEED_SOBOL)
    d = float(max(np.max(np.abs(S1[j] - ref.S1.values)), np.max(np.abs(ST[j] - ref.ST.values))))
    res["3_saltelli"] = dict(ok=bool(d < 1e-12), max_abs_diff=d)

    # 4 -------------------------------------------------------------------
    cf = pd.read_csv(W.OUT / "confidence.csv")
    pf = pd.read_csv(W.OUT / "premium.csv")
    meta = W.read_json(W.OUT / "confidence_meta.json")
    mono = bool(all((g.sort_values("eta").cost_bn_usd.diff().dropna() > 0).all() for _, g in pf.groupby(["rows", "horizon_yr"])))
    ceil_ok = bool(((cf.eta_max_capped <= cf.eta_cov + 1e-9) | cf.eta_max_capped.isna()).all())
    joint_ok = True
    for h, g in cf.groupby("horizon_yr"):
        single = g[g.rows != "all three"]
        joint = g[g.rows == "all three"].iloc[0]
        joint_ok &= bool(joint.eta_cov <= single.eta_cov.min() + 1e-6)
        if np.isfinite(joint.get("eta_max_capped", np.nan)):
            joint_ok &= bool(joint.eta_max_capped <= single.eta_max_capped.min() + 1e-6)
    res["4_confidence"] = dict(ok=bool(meta["max_kkt"] <= 1e-4 and mono and ceil_ok and joint_ok),
                               max_kkt=meta["max_kkt"], cost_rises_with_eta=mono, capped_below_cov=ceil_ok,
                               joint_below_single=joint_ok)

    # 5 -------------------------------------------------------------------
    mc = pd.read_csv(W.OUT / "mc_draws.csv")
    consistent = bool(((mc.coverage >= 1.0) == mc.attainable).all())
    pos = bool((mc[mc.attainable].cost_bn_usd > 0).all())
    res["5_montecarlo"] = dict(ok=consistent and pos, attainable_iff_coverage=consistent, costs_positive=pos)

    res["all_ok"] = bool(all(v["ok"] for v in res.values()))
    W.write_json(W.OUT / "checks.json", res)
    for k, v in res.items():
        print(k, v)
    print("checks", "PASS" if res["all_ok"] else "FAIL")
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
