"""WP6 step 2: evaluation, shortfall and regret matrices (eqs. 12-15).

For each methane case, TH and cap variant, n runs over the metrics whose optimum alpha*_n exists
(capped: attainable; uncapped: always) and m over all three metrics:
  E_{m|n} = sum_i alpha*_{n,i} b_{i,m} / B_{E,m}                        (eq. 12)
  S_{m|n} = max(0, 1 - E_{m|n})                                          (eq. 13)
  R_{m|n} = C_m(alpha*_n) - C*_m                                         (eq. 14)
  C_m(alpha*_n) = min { sum_i C_i(alpha_i) : alpha*_n <= alpha <= cap, b_m . alpha >= B_{E,m} }
                = +inf when no augmentation within capacity suffices      (eq. 15)
If C*_m itself does not exist (metric m not attainable within the caps), R_{m|n} = +inf as well.
Augmentation is solved with rpwork.solvers.augment (KKT-checked) and with the closed form for the
common power cost with lower bounds (alpha_i = clip(ref (lambda b_i/u_i)^(1/(gamma-1)), lo_i, cap_i),
bisection on lambda); both must agree.

Outputs: results/matrices.csv (one row per (case, TH, caps, m, n)), matrices_meta.json.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import wp6 as W
from rpwork import solvers as S


def closed_form_augment(measures, lower, b, B, caps):
    cms = [m.cost_model for m in measures]
    expo = 1.0 / (cms[0].gamma - 1.0)
    u = np.array([c.unit_cost for c in cms])
    ref = np.array([c.reference_scale for c in cms])
    bp = np.maximum(b, 0.0)
    lower = np.minimum(lower, caps)

    def alpha_of(lam):
        return np.clip(ref * np.power(lam * bp / u, expo), lower, caps)

    if alpha_of(0.0) @ b >= B:
        return alpha_of(0.0)
    if np.all(np.isfinite(caps)) and float(np.where(b > 0, caps, lower) @ b) < B:
        return None
    lo, hi = 0.0, 1.0
    while alpha_of(hi) @ b < B:
        hi *= 2.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if alpha_of(mid) @ b < B else (lo, mid)
    return alpha_of(0.5 * (lo + hi))


def augment(measures, alpha_n, b, B, caps):
    """(cost, alpha, check) of eq. 15, or (inf, None, {}) when infeasible within capacity."""
    a_cf = closed_form_augment(measures, alpha_n, b, B, caps)
    if a_cf is None:
        return float("inf"), None, {}
    c_cf = S.total_cost(measures, a_cf)
    if float(alpha_n @ b) >= B:            # already compliant: nothing to add
        return c_cf, a_cf, {"augmented": False}
    sol = S.augment(measures, alpha_n, b, B, upper=caps)
    d = abs(sol.cost - c_cf) / c_cf
    if d > W.COST_RTOL:
        raise S.SolverError(f"augmentation: solver and closed form disagree, cost {d:.2e}")
    return c_cf, a_cf, {"augmented": True, "cost_diff": d, "kkt": float(sol.kkt["stationarity"])}


def main() -> int:
    opt = pd.read_csv(W.OUT / "optima.csv")
    rows, worst, n_aug = [], 0.0, 0
    for (ch4, h, caps), g in opt.groupby(["ch4", "horizon_yr", "caps"]):
        P = W.problem(ch4, h)
        ms, cap = P.measures[caps], P.caps[caps]
        g = g.set_index("metric")
        cstar = {m: (g.loc[m, "cost_bn_usd"] * 1e9 if g.loc[m, "attainable"] else np.inf) for m in W.METRICS}
        for n in W.METRICS:
            if not g.loc[n, "attainable"]:
                continue
            a_n = np.array([g.loc[n, f"alpha_{x}_Mt"] * 1e9 for x in P.names])
            c_n = P.cost(a_n)
            for m in W.METRICS:
                E = float(a_n @ P.b[m]) / P.B[m]
                if np.isfinite(cstar[m]):
                    c_aug, _, chk = augment(ms, a_n, P.b[m], P.B[m], cap)
                else:
                    c_aug, chk = np.inf, {}
                if chk.get("augmented"):
                    n_aug += 1
                    worst = max(worst, chk["cost_diff"])
                rows.append(dict(ch4=ch4, horizon_yr=h, caps=caps, m=m, n=n, E=E, S=max(0.0, 1.0 - E),
                                 C_n_bn_usd=c_n / 1e9, C_m_of_n_bn_usd=c_aug / 1e9,
                                 C_star_m_bn_usd=cstar[m] / 1e9, R_bn_usd=(c_aug - cstar[m]) / 1e9,
                                 R_rel=(c_aug - cstar[m]) / cstar[m] if np.isfinite(cstar[m]) else np.inf))
    df = pd.DataFrame(rows)
    df.to_csv(W.OUT / "matrices.csv", index=False)
    diag = df[df.m == df.n]
    meta = dict(n_rows=len(df), n_augmentations=n_aug, max_aug_cost_diff=worst,
                diag_E_minus_1_max=float((diag.E - 1).abs().max()), diag_R_max_rel=float(diag.R_rel.abs().max()),
                min_R_rel=float(df.R_rel[np.isfinite(df.R_rel)].min()))
    W.write_json(W.OUT / "matrices_meta.json", meta)
    nf = df[(df.ch4 == "non_fossil")]
    for caps in W.CAPS:
        for h in (20.0, 50.0, 100.0):
            x = nf[(nf.caps == caps) & (nf.horizon_yr == h)]
            if len(x):
                print(f"  {caps} TH {h:g}: E[m|n]\n" + x.pivot(index="m", columns="n", values="E").round(3).to_string())
                print("  R_rel[m|n]\n" + x.pivot(index="m", columns="n", values="R_rel").round(3).to_string())
    print(f"  augmentations {n_aug}, max |solver - closed form| cost {worst:.1e}; diag E-1 {meta['diag_E_minus_1_max']:.1e}")
    print("matrices done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
