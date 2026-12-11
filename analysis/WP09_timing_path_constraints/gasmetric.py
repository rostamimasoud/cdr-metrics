"""WP9 step 6: gas-specific metric assignment for methane and nitrous oxide.

(a) One basket per gas, basket k held to its own metric m_k (problem eq. multigas-problem with
    K = 2): the 9 combinations of (m_CH4, m_N2O) were solved in WP8 (per_gas.py, per_gas.csv) with
    the same case, horizons and caps; they are taken from there (the WP8 results and code are
    reused directly in step 6) and the vertices of (b) reproduce them (checks.py).
(b) Weighted variant: each basket constraint replaced by the normalised blend with
    gas-specific weights theta_{s,m}:
        sum_m theta_{s,m} (sum_i u_{i,s} b_{i,m}) / B^{(s)}_{E,m} >= 1,  s = CH4, N2O,
    theta_{s,.} on the simplex in steps of 0.1 for each gas (step), 66 x 66 = 4,356
    combinations per TH and cap variant. Costs on totals, caps on totals, methane
    removal only in the CH4 basket. Attainability first (LP coverage of both baskets);
    least cost in the totals (total_rows: exact by the minimax theorem), rpwork.solvers.min_cost
    (KKT-checked); a split between the baskets is recovered by LP (split) and checked.

Outputs (results/): gasmetric_pure.csv (from WP8), gasmetric_weighted.csv.gz, gasmetric_meta.json.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

import static as ST
from rpwork import solvers as S

ADM = np.array([[True, n != "methane_removal"] for n in ST.NAMES])     # N x 2 (CH4, N2O)


def total_rows(credits) -> np.ndarray:
    """Exact linear description of the totals alpha for which a split u exists (both targets 1).
    By the minimax theorem (bilinear in u and mu, both sets compact and convex),
        exists u >= 0, sum_k u_ik = alpha_i, sum_i u_ik b_ik >= 1 (k = 1, 2)
        <=>  phi(mu) = sum_i alpha_i max_{k admissible} mu_k b_ik >= 1 for every mu in the simplex.
    phi is convex and piecewise linear in mu_1 = mu, so it suffices to impose it at mu = 0, 1 and
    at the kinks mu_i = b_i2 / (b_i1 + b_i2) in (0, 1). Each row is linear in alpha. The cost
    depends on alpha only, so the problem becomes a single-portfolio problem with
    these rows and no split variables, whose flat directions stalled the u-space solver where the
    two baskets' credits are near proportional (same theta for both gases)."""
    b1, b2 = credits[:, 0], credits[:, 1]
    both = ADM[:, 1]
    mus = {0.0, 1.0}
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(both & (b1 + b2 != 0), b2 / (b1 + b2), np.nan)
    mus |= {float(x) for x in k if np.isfinite(x) and 0.0 < x < 1.0}
    rows = [np.where(both, np.maximum(mu * b1, (1.0 - mu) * b2), mu * b1) for mu in sorted(mus)]
    return np.array(rows)


def split(alpha, credits) -> np.ndarray:
    """A split u (N x 2) of the totals meeting both baskets (LP: max the smaller basket value)."""
    from scipy.optimize import linprog
    N = len(alpha)
    # variables u_i1 (u_i2 = alpha_i - u_i1), z ; max z s.t. sum u_i1 b_i1 >= z, sum (alpha-u) b_i2 >= z
    lb = np.where(ADM[:, 1], 0.0, alpha)            # methane removal wholly in the CH4 basket
    sc = np.maximum(alpha, 1.0)
    A_ub = np.array([np.r_[-credits[:, 0] * sc, 1.0], np.r_[credits[:, 1] * sc, 1.0]])
    b_ub = np.array([0.0, float(alpha @ credits[:, 1])])
    res = linprog(np.r_[np.zeros(N), -1.0], A_ub=A_ub, b_ub=b_ub,
                  bounds=[(l / s, a / s) for l, a, s in zip(lb, alpha, sc)] + [(None, None)], method="highs")
    u1 = res.x[:N] * sc
    return np.column_stack([u1, alpha - u1])


def solve_weighted(ms, credits, caps):
    """Least cost of the two blended baskets in totals (total_rows), rpwork.solvers.min_cost
    (KKT-checked)."""
    A = total_rows(credits)
    return S.min_cost(ms, [(a, 1.0) for a in A], upper=caps)


def basket_credits(P, th_ch4, th_n2o) -> np.ndarray:
    cols = []
    for s, th in (("CH4", th_ch4), ("N2O", th_n2o)):
        cols.append(sum(t * P.b[m] / P.B_gas[(s, m)] for t, m in zip(th, ST.METRICS)))
    return np.column_stack(cols)


def coverage(credits, caps) -> float:
    """Largest common fraction of both basket targets attainable within caps (LP on totals)."""
    if not np.any(np.isfinite(caps)):
        return np.inf
    A = total_rows(credits)
    t, _ = S.max_coverage(A, np.ones(len(A)), upper=caps, t_max=10.0)
    return float(t)


def main() -> int:
    t0 = time.time()
    pure = pd.read_csv(ST.WP8 / "per_gas.csv")
    pure.to_csv(ST.OUT / "gasmetric_pure.csv", index=False)
    rows, worst = [], 0.0
    sim = ST.simplex()
    for h in ST.HORIZONS:
        P = ST.static(h)
        for caps in ST.CAPS:
            ms, up = P.measures[caps], P.caps[caps]
            for a, th1 in enumerate(sim):
                for b, th2 in enumerate(sim):
                    cr = basket_credits(P, th1, th2)
                    cov = coverage(cr, up)
                    r = dict(horizon_yr=h, caps=caps, **{f"theta_CH4_{m}": t for m, t in zip(ST.METRICS, th1)},
                             **{f"theta_N2O_{m}": t for m, t in zip(ST.METRICS, th2)}, coverage=cov,
                             attainable=bool(cov >= 1.0))
                    if cov >= 1.0:
                        sol = solve_weighted(ms, cr, up)
                        worst = max(worst, float(sol.kkt["stationarity"]))
                        al = sol.alpha
                        u = split(al, cr)
                        bv = (u * np.where(ADM, cr, 0.0)).sum(axis=0)
                        E = P.E(al)
                        r.update(cost_bn_usd=sol.cost / 1e9, basket_CH4=float(bv[0]), basket_N2O=float(bv[1]),
                                 **{f"E_{m}_all": E[m] for m in ST.METRICS},
                                 **{f"alpha_{n}_Mt": x / ST.MT for n, x in zip(ST.NAMES, al)},
                                 **{f"u_CH4_{n}_Mt": x / ST.MT for n, x in zip(ST.NAMES, u[:, 0])})
                    else:
                        r["cost_bn_usd"] = np.inf
                    rows.append(r)
            print(f"  TH {h:5.0f} {caps:8s} done ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ST.OUT / "gasmetric_weighted.csv.gz", index=False)
    cap = df[df.caps == "capped"]
    ok = df[df.attainable]
    meta = dict(n=int(len(df)), max_kkt=worst, seconds=time.time() - t0,
                min_basket_value_of_split=float(ok[["basket_CH4", "basket_N2O"]].min().min()),
                unattainable_capped_share_by_th={f"{h:g}": float(1 - cap[cap.horizon_yr == h].attainable.mean())
                                                 for h in ST.HORIZONS})
    ST.W.write_json(ST.OUT / "gasmetric_meta.json", meta)
    print(df[df.attainable].groupby(["horizon_yr", "caps"]).cost_bn_usd.agg(["min", "max"]).round(1).to_string())
    print(meta)
    print("gasmetric done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
