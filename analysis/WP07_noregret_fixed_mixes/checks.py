"""WP7 checks (results/checks.json); every check must pass.

1  The WP6 optima used here are reproduced by the closed form (cost rel 1e-9, alpha rel 1e-4).
2  Fixed mix: lambda_m s meets B_Em exactly (rel 1e-12); C(alpha*_n / E) = C*_n E^-gamma (rel 1e-10,
   power cost homogeneous of degree gamma); the diagonal m = n has value 0 (1e-10).
3  A fixed mix within capacity can never beat the re-optimised cost: value >= -1e-9 wherever it is
   within caps; every negative value is a mix outside capacity (flagged).
4  N is a subset of the measures deployed in every alpha*_m and in alpha_R; Delta_i in [0, 1].
5  Timing free: the shares rebuilt from WP9 deployment.csv sum to E_m = 1 for every schedule (1e-6).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import wp7 as W
from rpwork import solvers as S


def closed_form(measures, b, B, caps):
    cms = [m.cost_model for m in measures]
    expo = 1.0 / (cms[0].gamma - 1.0)
    u = np.array([c.unit_cost for c in cms])
    ref = np.array([c.reference_scale for c in cms])
    bp = np.maximum(b, 0.0)
    f = lambda lam: np.minimum(ref * np.power(lam * bp / u, expo), caps)  # noqa: E731
    lo, hi = 0.0, 1.0
    while f(hi) @ b < B:
        hi *= 2.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) @ b < B else (lo, mid)
    return f(hi)


def main() -> int:
    res = {}
    o = W.optima()
    worst_c, worst_a = 0.0, 0.0
    for (ch4, caps), g in o[o.attainable == True].groupby(["ch4", "caps"]):  # noqa: E712
        ms = W.measures(ch4, caps)
        cap = S.caps_of(ms)
        for _, r in g.iterrows():
            a = closed_form(ms, W.credits_of(r), float(r.B_E), cap)
            ref = W.alpha_of(r)
            worst_c = max(worst_c, abs(S.total_cost(ms, a) / (float(r.cost_bn_usd) * 1e9) - 1))
            pos = ref > 0
            worst_a = max(worst_a, float(np.max(np.abs(a[pos] / ref[pos] - 1))))
    res["1_wp6_optima"] = dict(ok=bool(worst_c < 1e-9 and worst_a < 1e-4), max_cost_rel=worst_c, max_alpha_rel=worst_a)

    f = pd.read_csv(W.OUT / "fixedmix.csv")
    gam = W.measures("non_fossil", "capped")[0].cost_model.gamma
    homog = float((f.fixed_cost_bn_usd / (f.C_star_n_bn_usd * f.E_m_of_n ** -gam) - 1).abs().max())
    worst_meet = 0.0
    for (ch4, caps, h), g in f.groupby(["ch4", "caps", "horizon_yr"]):
        oo = o[(o.ch4 == ch4) & (o.caps == caps) & (o.horizon_yr == h)].set_index("metric")
        for _, r in g.iterrows():
            a_n = W.alpha_of(oo.loc[r.n])
            a = r.lambda_m * a_n / a_n.sum()
            worst_meet = max(worst_meet, abs(float(a @ W.credits_of(oo.loc[r.m])) / float(oo.loc[r.m, "B_E"]) - 1))
    diag = float(f[f.m == f.n].value_reopt_rel.abs().max())
    res["2_fixed_mix"] = dict(ok=bool(worst_meet < 1e-12 and homog < 1e-10 and diag < 1e-10), meets_target=worst_meet,
                              homogeneity=homog, diagonal=diag)

    v = f[f.value_reopt_rel.notna()]
    inside = v[v.within_caps]
    neg_outside = v[(v.value_reopt_rel < -1e-9)]
    res["3_no_free_lunch"] = dict(ok=bool(inside.value_reopt_rel.min() >= -1e-9 and (~neg_outside.within_caps).all()),
                                  min_inside=float(inside.value_reopt_rel.min()), negative_cells=int(len(neg_outside)))

    nr = pd.read_csv(W.OUT / "noregret.csv")
    dl = pd.read_csv(W.OUT / "delta.csv")
    sub = True
    for _, r in nr[nr.alpha_R == True].iterrows():  # noqa: E712
        N = set(str(r.N).split(","))
        sub &= N <= set(str(r.in_all_metric_optima).split(",")) and N <= set(str(r.in_alpha_R).split(","))
    res["4_noregret"] = dict(ok=bool(sub and dl.delta.between(0, 1).all()), N_subset=bool(sub),
                             delta_min=float(dl.delta.min()), delta_max=float(dl.delta.max()))

    s = pd.read_csv(W.WP9 / "schedules.csv")
    dep = pd.read_csv(W.WP9 / "deployment.csv")
    worst = 0.0
    for caps in W.CAPS:
        for h in W.HORIZONS:
            opt = s[(s.caps == caps) & (s.horizon_yr == h) & (s.kind == "metric optimum")].set_index("metric")
            if not all(bool(opt.loc[m, "attainable"]) for m in W.METRICS):
                continue
            D = W.schedule(h, caps == "capped")
            for m in W.METRICS:
                u = W.schedule_vector(dep, h, caps, m, D)
                worst = max(worst, abs(float(D.credits(m) @ u) / D.B[m] - 1))
    res["5_timing_shares"] = dict(ok=bool(worst < 1e-6), max_dev=worst)

    res["all_ok"] = bool(all(x["ok"] for x in res.values()))
    W.write_json(W.OUT / "checks.json", res)
    for k, x in res.items():
        print(k, x)
    print("checks", "PASS" if res["all_ok"] else "FAIL")
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
