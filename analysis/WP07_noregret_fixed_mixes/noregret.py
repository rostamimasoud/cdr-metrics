"""WP7 step 1: the no-regret set N and the metric-sensitivity statistic Delta_i.

  N        = {i : alpha*_{m,i} > 0 for every m in M and alpha_{R,i} > 0}                 (eq. 19)
  Delta_i  = max_m alpha*_{m,i} b_{i,m} / B_{E,m} - min_m alpha*_{m,i} b_{i,m} / B_{E,m}  (eq. 20)
per methane case, cap variant and TH. N needs every alpha*_m and alpha_R; Delta_i needs every
alpha*_m. Where a metric is not attainable within capacity (WP5 Table 1) neither is defined for the
capped problem, and reports the uncapped portfolios instead (the uncapped rows).

with the upstream power cost C'(0) = 0, a measure with b_{i,m} > 0 always enters the
least-cost portfolio, so N may follow from the signs of b alone. This is tested, not assumed:
sign_set = {i : b_{i,m} > 0 for every m}; the row reports whether N == sign_set.

There is no established threshold for a "large" Delta_i, so none is set: Delta_i is reported
for every measure and the measures are ranked by it.

Timing free (WP9 schedules, every measure may start at any decision time): N from the totals of
the three least-cost schedules and of the simultaneous-compliance schedule.

Outputs (results/): noregret.csv (one row per case, caps, TH), delta.csv (one row per measure),
noregret_timing.csv, noregret_meta.json.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import wp7 as W


def main() -> int:
    o, rb = W.optima(), W.robust()
    rows, drows = [], []
    for ch4 in W.CH4_CASES:
        for caps in W.CAPS:
            for h in W.HORIZONS:
                g = o[(o.ch4 == ch4) & (o.caps == caps) & (o.horizon_yr == h)].set_index("metric")
                att = {m: bool(g.loc[m, "attainable"]) for m in W.METRICS}
                r = rb[(rb.ch4 == ch4) & (rb.caps == caps) & (rb.horizon_yr == h)]
                has_R = bool(len(r)) and bool(r.alpha_R_solved.iloc[0]) and bool(r.alpha_R_exists.iloc[0])
                row = dict(ch4=ch4, caps=caps, horizon_yr=h, all_attainable=all(att.values()), alpha_R=has_R,
                           **{f"attainable_{m}": att[m] for m in W.METRICS})
                b = {m: W.credits_of(g.loc[m]) for m in W.METRICS}
                sign = np.all([b[m] > 0 for m in W.METRICS], axis=0)
                row["sign_set"] = ",".join(n for n, s in zip(W.NAMES, sign) if s)
                if all(att.values()):
                    dep = np.all([W.deployed(W.alpha_of(g.loc[m])) for m in W.METRICS], axis=0)
                    share = np.array([[float(g.loc[m, f"cool_share_{n}"]) for n in W.NAMES] for m in W.METRICS])
                    delta = share.max(axis=0) - share.min(axis=0)
                    for i, n in enumerate(W.NAMES):
                        drows.append(dict(ch4=ch4, caps=caps, horizon_yr=h, measure=n, delta=delta[i],
                                          argmax_metric=W.METRICS[int(np.argmax(share[:, i]))],
                                          argmin_metric=W.METRICS[int(np.argmin(share[:, i]))],
                                          **{f"share_{m}": share[j, i] for j, m in enumerate(W.METRICS)},
                                          in_all_metric_optima=bool(dep[i])))
                    rank = [W.NAMES[i] for i in np.argsort(-delta)]
                    row.update(delta_rank=",".join(rank), delta_max=float(delta.max()),
                               in_all_metric_optima=",".join(n for n, d in zip(W.NAMES, dep) if d))
                    if has_R:
                        aR = W.alpha_of(r.iloc[0])
                        N = dep & W.deployed(aR)
                        row.update(N=",".join(n for n, x in zip(W.NAMES, N) if x), N_size=int(N.sum()),
                                   N_equals_sign_set=bool(np.array_equal(N, sign)),
                                   in_alpha_R=",".join(n for n, x in zip(W.NAMES, W.deployed(aR)) if x))
                rows.append(row)
    df, dd = pd.DataFrame(rows), pd.DataFrame(drows)
    df.to_csv(W.OUT / "noregret.csv", index=False)
    dd.to_csv(W.OUT / "delta.csv", index=False)

    # timing free (WP9, non-fossil methane)
    s = pd.read_csv(W.WP9 / "schedules.csv")
    dep9 = pd.read_csv(W.WP9 / "deployment.csv")
    trows = []
    for caps in W.CAPS:
        for h in W.HORIZONS:
            g = s[(s.caps == caps) & (s.horizon_yr == h)]
            opt = g[g.kind == "metric optimum"].set_index("metric")
            sim = g[g.kind == "simultaneous compliance"]
            ok = all(bool(opt.loc[m, "attainable"]) for m in W.METRICS) and bool(sim.attainable.iloc[0])
            row = dict(caps=caps, horizon_yr=h, defined=ok)
            if ok:
                dep = np.all([W.deployed(W.alpha_of(opt.loc[m])) for m in W.METRICS], axis=0)
                N = dep & W.deployed(W.alpha_of(sim.iloc[0]))
                row.update(N=",".join(n for n, x in zip(W.NAMES, N) if x), N_size=int(N.sum()))
            if all(bool(opt.loc[m, "attainable"]) for m in W.METRICS):
                # Delta_i with timing: share of B_Em delivered by measure i in the metric-m schedule,
                # sum_n u_{i,n} b_{i,m}(t_n) / B_Em (eq. 20 with the start-dependent credit)
                D = W.schedule(h, caps == "capped")
                share = np.array([(D.u(W.schedule_vector(dep9, h, caps, m, D)) * D.credits(m).reshape(D.N, D.T))
                                  .sum(axis=1) / D.B[m] for m in W.METRICS])
                delta = share.max(axis=0) - share.min(axis=0)
                row.update({f"delta_{n}": float(x) for n, x in zip(W.NAMES, delta)})
                row["delta_rank"] = ",".join(W.NAMES[i] for i in np.argsort(-delta))
            trows.append(row)
    dt = pd.DataFrame(trows)
    dt.to_csv(W.OUT / "noregret_timing.csv", index=False)

    d = df[df.alpha_R == True]  # noqa: E712
    meta = dict(cells_with_N=int(len(d)), N_equals_sign_set_all=bool(d.N_equals_sign_set.all()),
                N_nonempty_all=bool((d.N_size > 0).all()),
                timing_cells=int(dt.defined.sum()), timing_N_all_six=bool((dt[dt.defined].N_size == 6).all()))
    W.write_json(W.OUT / "noregret_meta.json", meta)
    nf = df[df.ch4 == "non_fossil"]
    print(nf[["caps", "horizon_yr", "all_attainable", "alpha_R", "N", "sign_set", "N_equals_sign_set", "delta_rank"]]
          .to_string())
    piv = dd[dd.ch4 == "non_fossil"].pivot_table(index=["caps", "measure"], columns="horizon_yr", values="delta")
    print(piv.round(3).to_string())
    print(dt[["caps", "horizon_yr", "defined", "N_size", "delta_rank"] + [f"delta_{n}" for n in W.NAMES]].round(3).to_string())
    print(meta)
    print("noregret done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
