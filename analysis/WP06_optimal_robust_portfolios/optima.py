"""WP6 steps 1 and 4: metric-specific least-cost portfolios C*_m (eq. 9) and the reported outputs.

For every methane case, TH, metric m and cap variant:
  * attainability first: with caps, coverage = sum_i max(b_im, 0) cap_i / B_Em < 1 means
    no portfolio exists; the row reports the largest attainable fraction (= coverage) and the
    uncapped optimum stands in for it;
  * alpha*_m by rpwork.solvers.min_cost (KKT-checked) and by the closed form of the upstream common
    power cost (cipo Portfolio.analytic_power_cost_solution, measures with b <= 0 get zero);
    reported alpha is the closed form, the two must agree (wp6.COST_RTOL, ALPHA_RTOL);
  * the reported outputs: target and per-unit compensation; deployment, cooling shares
    alpha_i b_im / B_Em and cost shares; dT_net(t) and its integral (series.csv.gz); residual
    warming int_0^TH dT_net^2 dt (exact) and peak |dT_net| on [0, TH]; capacity binding;
    benchmarks: permanent removal (BECCS) alone for the whole target, methane removal alone for
    the CH4 part of the target only (it cannot offset N2O).

Outputs (results/): optima.csv, benchmarks.csv, series.csv.gz, optima_meta.json.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

import wp6 as W
from rpwork import solvers as S


def closed_form(measures, b, B, caps):
    """Least cost for a common power cost and one constraint b.alpha >= B (bisection on lambda)."""
    cms = [m.cost_model for m in measures]
    gam = {c.gamma for c in cms}
    assert len(gam) == 1
    expo = 1.0 / (gam.pop() - 1.0)
    u = np.array([c.unit_cost for c in cms])
    ref = np.array([c.reference_scale for c in cms])
    bp = np.maximum(b, 0.0)

    def alpha_of(lam):
        return np.minimum(ref * np.power(lam * bp / u, expo), caps)

    lo, hi = 0.0, 1.0
    while alpha_of(hi) @ b < B:
        hi *= 2.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if alpha_of(mid) @ b < B else (lo, mid)
    return alpha_of(0.5 * (lo + hi))


def solve_single(measures, b, B, caps):
    """(alpha, stationarity, max rel alpha diff, rel cost diff, shadow price) or None if unattainable."""
    if np.all(np.isfinite(caps)) and float(np.maximum(b, 0) @ caps) < B:
        return None
    sol = S.min_cost(measures, [(b, B)], upper=caps)
    a = closed_form(measures, b, B, caps)
    pos = a > 0
    diff = float(np.max(np.abs(sol.alpha[pos] - a[pos]) / a[pos]))
    c_cf = S.total_cost(measures, a)
    dcost = (sol.cost - c_cf) / c_cf
    stray = float(np.max(sol.alpha[~pos])) if np.any(~pos) else 0.0
    if diff > W.ALPHA_RTOL or abs(dcost) > W.COST_RTOL or stray > 1e-6 * float(np.max(a)) \
            or float(b @ a) < B * (1 - 1e-12):
        raise S.SolverError(f"solver and closed form disagree: alpha {diff:.2e}, cost {dcost:.2e}")
    lam = float(sol.multipliers[0]) if sol.multipliers is not None else float("nan")
    return a, float(sol.kkt["stationarity"]), diff, dcost, lam


def portfolio_row(P: W.Problem, alpha, m, caps) -> dict:
    alpha = np.asarray(alpha, float)
    cap = P.caps[caps]
    r = P.evaluate(alpha)
    for n, a, bi, c in zip(P.names, alpha, P.b[m], cap):
        r[f"alpha_{n}_Mt"] = a / 1e9
        r[f"cool_share_{n}"] = a * bi / P.B[m]
        r[f"at_cap_{n}"] = bool(np.isfinite(c) and a >= c * (1 - 1e-6))
    for n, s in zip(P.names, P.cost_shares(alpha)):
        r[f"cost_share_{n}"] = float(s)
    return r


def main() -> int:
    t0 = time.time()
    W.OUT.mkdir(exist_ok=True)
    rows, bench, series = [], [], []
    for ch4 in W.CH4_CASES:
        for h in W.HORIZONS:
            P = W.problem(ch4, h)
            for m in W.METRICS:
                for caps in W.CAPS:
                    ms = P.measures[caps]
                    key = dict(ch4=ch4, horizon_yr=h, metric=m, caps=caps, B_E=P.B[m],
                               coverage=P.coverage(m, caps))
                    key.update({f"b_{n}": bi for n, bi in zip(P.names, P.b[m])})
                    sol = solve_single(ms, P.b[m], P.B[m], P.caps[caps])
                    row = dict(key, attainable=sol is not None)
                    if sol is not None:
                        a, stat, diff, dcost, lam = sol
                        row.update(portfolio_row(P, a, m, caps), kkt_stationarity=stat,
                                   closed_form_alpha_diff=diff, closed_form_cost_diff=dcost,
                                   shadow_price_usd_per_unit=lam)
                        for t, v, cv in zip(W.SERIES_T, P.net(a, W.SERIES_T), P.cum_net(a, W.SERIES_T)):
                            series.append(dict(ch4=ch4, horizon_yr=h, metric=m, caps=caps, t_yr=t,
                                               dT_net_K=float(v), cum_dT_net_K_yr=float(cv)))
                    rows.append(row)
                # benchmarks: single measures, uncapped deployment, with cap usage
                i_p, i_m = P.names.index("beccs"), P.names.index("methane_removal")
                for name, i, target in (("permanent_only", i_p, P.B[m]), ("methane_removal_only_CH4_part", i_m, P.B_ch4[m])):
                    a = np.zeros(len(P.names))
                    a[i] = target / P.b[m][i]
                    bench.append(dict(ch4=ch4, horizon_yr=h, metric=m, benchmark=name, target=target,
                                      deployment_Mt=a[i] / 1e9, cap_use=a[i] / P.caps["capped"][i],
                                      cost_bn_usd=P.cost(a) / 1e9,
                                      **({"residual_warming_share": P.Q(a) / P.Q.c0} if name == "permanent_only" else {})))
            print(f"  {ch4:10s} TH {h:5.0f} done ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(W.OUT / "optima.csv", index=False)
    pd.DataFrame(bench).to_csv(W.OUT / "benchmarks.csv", index=False)
    pd.DataFrame(series).to_csv(W.OUT / "series.csv.gz", index=False)
    ok = df[df.attainable]
    meta = dict(n=len(df), n_attainable=int(len(ok)),
                max_kkt=float(ok.kkt_stationarity.max()), max_alpha_diff=float(ok.closed_form_alpha_diff.max()),
                max_cost_diff=float(ok.closed_form_cost_diff.abs().max()),
                unattainable_capped={f"{r.ch4}/{r.metric}/{r.horizon_yr:g}": r.coverage
                                     for r in df[~df.attainable].itertuples()},
                seconds=time.time() - t0)
    W.write_json(W.OUT / "optima_meta.json", meta)
    nf = df[(df.ch4 == "non_fossil")]
    print(nf.pivot_table(index=["metric", "caps"], columns="horizon_yr", values="cost_bn_usd").round(0).to_string())
    print(f"  max KKT {meta['max_kkt']:.1e}; solver vs closed form: alpha {meta['max_alpha_diff']:.1e}, "
          f"cost {meta['max_cost_diff']:.1e}")
    print("optima done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
