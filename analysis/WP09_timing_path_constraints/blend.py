"""WP9 step 5: blended metrics.

Eq. 37: sum_m theta_m B_m(alpha; TH) / B_E,m(TH) >= 1, sum theta = 1, theta >= 0, tested on the
theta simplex in steps of 0.1 (66 points); where the blend is not attainable within capacity the
region is reported as a result (attainability, uncapped portfolio).
The blend is one linear constraint with credits b_theta = sum_m theta_m b_m / B_E,m and target 1, so
the least-cost portfolio is the upstream closed form (static.closed_form); coverage = max share of the
blend attainable within caps = sum_i max(b_theta,i, 0) cap_i.
For every theta: attainability, least cost, deployment, cooling shares under the blend, and E_m
of the portfolio under each pure metric (how far the blend leaves each metric short).

Outputs (results/): blend.csv, blend_meta.json.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import static as ST


def main() -> int:
    rows = []
    for h in ST.HORIZONS:
        P = ST.static(h)
        for caps in ST.CAPS:
            ms, up = P.measures[caps], P.caps[caps]
            for th in ST.simplex():
                bt = sum(t * P.b[m] / P.B[m] for t, m in zip(th, ST.METRICS))
                cov = float(np.maximum(bt, 0.0) @ up) if caps == "capped" else np.inf
                a = ST.closed_form(ms, bt, 1.0, up)
                r = dict(horizon_yr=h, caps=caps, **{f"theta_{m}": t for m, t in zip(ST.METRICS, th)},
                         coverage=cov, attainable=a is not None)
                if a is not None:
                    E = P.E(a)
                    r.update(cost_bn_usd=P.cost(a) / 1e9, blend_value=float(bt @ a),
                             **{f"E_{m}": E[m] for m in ST.METRICS},
                             min_E=min(E.values()), argmin_E=min(E, key=E.get),
                             **{f"alpha_{n}_Mt": x / ST.MT for n, x in zip(ST.NAMES, a)},
                             **{f"blend_share_{n}": x * b for n, x, b in zip(ST.NAMES, a, bt)})
                else:
                    r["cost_bn_usd"] = np.inf
                rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(ST.OUT / "blend.csv", index=False)
    cap = df[df.caps == "capped"]
    meta = dict(n=int(len(df)),
                unattainable_capped_by_th={f"{h:g}": int((~cap[cap.horizon_yr == h].attainable).sum())
                                           for h in ST.HORIZONS},
                max_theta_dT_attainable_capped={f"{h:g}": float(cap[(cap.horizon_yr == h) & cap.attainable]
                                                                .theta_dT.max()) for h in ST.HORIZONS})
    ST.W.write_json(ST.OUT / "blend_meta.json", meta)
    summ = df[df.attainable].groupby(["horizon_yr", "caps"]).cost_bn_usd.agg(["min", "max"])
    print(summ.round(1).to_string())
    print(meta)
    print("blend done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
