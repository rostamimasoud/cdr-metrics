"""WP6 step 5: test of the last sentence of the storage-by-metric remark:
"This factor [the storage factor D_{i,m}/D_{i,CT}], not the gas factor, is what makes metric
choice change the least-cost portfolio."

Metric m changes two things relative to CT: the target, B_{E,m} instead of B_{E,CT} (through the
gas metric of the emitted gases), and the per-unit credits b_{i,m} = Psi_m / D_{i,m} (through the
storage factor). Two counterfactual optima separate them, for m in {CRF, dT}:
  gas only      b_i = b_{i,CT} Psi_m / Psi_CT (storage factors as under CT), target B_{E,m}
  storage only  b_i = b_{i,m},                  target B_{E,CT} Psi_m / Psi_CT (gas factor as CT)
Composition = cost shares ("cost shares by measure", dimensionless across metrics);
distance to the CT optimum = total variation 0.5 sum_i |s_i - s_i^CT|.
With the upstream common power cost and no caps, scaling the target scales every alpha_i by one
factor, so "gas only" reproduces the CT composition exactly and "storage only" the metric-m
composition exactly: the sentence holds by construction. With caps, a larger target makes more
caps bind, so the gas factor also moves the composition; the script quantifies both.
For methane removal the "storage factor" Psi_m / b_{i,m} contains the metric of the removed gas
(CH4_gas); this is the measure-dependent factor of the translation layer (WP3), not the gas factor
of the emissions.

Output: results/remark_test.csv, remark_test.json.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import optima as O
import wp6 as W


def shares(P, a):
    return P.cost_shares(a)


def tv(x, y):
    return 0.5 * float(np.sum(np.abs(np.asarray(x) - np.asarray(y))))


def main() -> int:
    rows = []
    for ch4 in W.CH4_CASES:
        for h in W.HORIZONS:
            P = W.problem(ch4, h)
            for caps in W.CAPS:
                ms, cap = P.measures[caps], P.caps[caps]
                ct = O.solve_single(ms, P.b["CT"], P.B["CT"], cap)
                if ct is None:
                    continue
                s_ct = shares(P, ct[0])
                for m in ("CRF", "dT"):
                    r = dict(ch4=ch4, horizon_yr=h, caps=caps, metric=m)
                    act = O.solve_single(ms, P.b[m], P.B[m], cap)
                    gas = O.solve_single(ms, P.b["CT"] * P.psi[m] / P.psi["CT"], P.B[m], cap)
                    sto = O.solve_single(ms, P.b[m], P.B["CT"] * P.psi[m] / P.psi["CT"], cap)
                    r.update(attainable_actual=act is not None, attainable_gas_only=gas is not None,
                             attainable_storage_only=sto is not None,
                             target_ratio=(P.B[m] / P.psi[m]) / (P.B["CT"] / P.psi["CT"]))
                    if act is not None:
                        r["tv_actual"] = tv(shares(P, act[0]), s_ct)
                    if gas is not None:
                        r["tv_gas_only"] = tv(shares(P, gas[0]), s_ct)
                    if sto is not None:
                        r["tv_storage_only"] = tv(shares(P, sto[0]), s_ct)
                        if act is not None:
                            r["tv_storage_only_vs_actual"] = tv(shares(P, sto[0]), shares(P, act[0]))
                    rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(W.OUT / "remark_test.csv", index=False)
    unc = df[df.caps == "uncapped"]
    cap = df[(df.caps == "capped") & df.attainable_actual]
    out = dict(
        uncapped_max_tv_gas_only=float(unc.tv_gas_only.max()),
        uncapped_max_tv_storage_only_vs_actual=float(unc.tv_storage_only_vs_actual.max()),
        uncapped_tv_actual_range=[float(unc.tv_actual.min()), float(unc.tv_actual.max())],
        capped_tv_actual_range=[float(cap.tv_actual.min()), float(cap.tv_actual.max())],
        capped_tv_gas_only_range=[float(cap.tv_gas_only.min()), float(cap.tv_gas_only.max())],
        capped_tv_storage_only_range=[float(cap.tv_storage_only.min()), float(cap.tv_storage_only.max())],
        capped_cells_gas_only_larger=int((cap.tv_gas_only > cap.tv_storage_only).sum()),
        capped_cells=int(len(cap)))
    W.write_json(W.OUT / "remark_test.json", out)
    print(df[(df.ch4 == "non_fossil")].round(4).to_string(index=False))
    for k, v in out.items():
        print(f"  {k}: {v}")
    print("remark done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
