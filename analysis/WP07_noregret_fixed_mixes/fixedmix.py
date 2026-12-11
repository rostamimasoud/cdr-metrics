"""WP7 step 2: fixed-mix scaling against re-optimisation.

As defined: a fixed mix s (sum_i s_i = 1) is scaled to metric m,
    alpha_fixed_m = lambda_m s,   lambda_m = B_Em / sum_i s_i b_im,
cost sum_i C_i(lambda_m s_i), compared with the re-optimised C*_m; the difference is the value of
re-optimising. s is the share vector of a metric-specific optimum alpha*_n,
s = alpha*_n / sum_i alpha*_{n,i}. Then alpha_fixed_m = alpha*_n / E_{m|n}: the normalisation of s
cancels, so mixing kg CO2 and kg CH4 in sum_i alpha_i (methane removal) does not affect the result.
A fixed mix that exceeds a capacity is reported and flagged, not repaired.

the upstream power cost C_i(x) = u_i r_i (x / r_i)^gamma / gamma with a common gamma is homogeneous of
degree gamma, so C(alpha*_n / E) = C*_n E^-gamma exactly; checks.py tests this identity.

For every methane case, cap variant, TH and pair (m, n): fixed-mix cost, its excess over C*_m
(value of re-optimisation, absolute and relative), within-capacity flag, and, for comparison, the
WP6 augmentation regret R_{m|n} (eq. 15, only adds deployment). The matrix is reported where
alpha*_n exists and C*_m is defined: capped only where both metrics are attainable, uncapped at every
TH.

Outputs (results/): fixedmix.csv, fixedmix_meta.json.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import wp7 as W
from rpwork import solvers as S


def main() -> int:
    o = W.optima()
    mx = pd.read_csv(W.WP6 / "matrices.csv")
    rows = []
    for ch4 in W.CH4_CASES:
        for caps in W.CAPS:
            ms = W.measures(ch4, caps)
            cap = S.caps_of(ms)
            for h in W.HORIZONS:
                g = o[(o.ch4 == ch4) & (o.caps == caps) & (o.horizon_yr == h)].set_index("metric")
                for n in W.METRICS:
                    if not bool(g.loc[n, "attainable"]):
                        continue
                    a_n = W.alpha_of(g.loc[n])
                    s = a_n / a_n.sum()
                    for m in W.METRICS:
                        b = W.credits_of(g.loc[m])
                        B = float(g.loc[m, "B_E"])
                        lam = B / float(s @ b)
                        a = lam * s
                        cost = S.total_cost(ms, a)
                        within = bool(np.all(a <= cap * (1 + 1e-9)))
                        att_m = bool(g.loc[m, "attainable"])
                        c_star = float(g.loc[m, "cost_bn_usd"]) * 1e9 if att_m else np.nan
                        E = float(a_n @ b) / B
                        r = mx[(mx.ch4 == ch4) & (mx.caps == caps) & (mx.horizon_yr == h) & (mx.m == m) & (mx.n == n)]
                        row = dict(ch4=ch4, caps=caps, horizon_yr=h, m=m, n=n, E_m_of_n=E, scale=1.0 / E,
                                   lambda_m=lam, fixed_cost_bn_usd=cost / 1e9, within_caps=within,
                                   over_cap=",".join(nm for nm, x, c in zip(W.NAMES, a, cap) if x > c * (1 + 1e-9)),
                                   C_star_m_bn_usd=c_star / 1e9, C_star_n_bn_usd=float(g.loc[n, "cost_bn_usd"]),
                                   value_reopt_bn_usd=(cost - c_star) / 1e9,
                                   value_reopt_rel=(cost - c_star) / c_star if att_m else np.nan,
                                   R_aug_rel=float(r.R_rel.iloc[0]) if len(r) else np.nan,
                                   C_aug_bn_usd=float(r.C_m_of_n_bn_usd.iloc[0]) if len(r) else np.nan)
                        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(W.OUT / "fixedmix.csv", index=False)
    off = df[(df.m != df.n) & df.value_reopt_rel.notna()]
    meta = dict(cells=int(len(off)), min_value_rel=float(off.value_reopt_rel.min()),
                outside_caps=int((~off.within_caps & (off.caps == "capped")).sum()))
    W.write_json(W.OUT / "fixedmix_meta.json", meta)
    nf = df[(df.ch4 == "non_fossil")]
    for caps in W.CAPS:
        p = nf[nf.caps == caps].pivot_table(index=["horizon_yr", "n"], columns="m", values="value_reopt_rel")
        print(caps, "value of re-optimisation (fixed / C*_m - 1), rows: mix of n, cols: metric m")
        print(p.round(3).to_string())
    print(nf[(nf.caps == "capped") & ~nf.within_caps][["horizon_yr", "n", "m", "scale", "over_cap", "value_reopt_rel"]].to_string())
    print(meta)
    print("fixedmix done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
