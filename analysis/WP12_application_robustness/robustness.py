"""WP12 step 2: robustness of the agricultural results to the horizon and to key parameters.

Horizon: every result is computed at TH = 20, 30, 50, 75, 100, 120, 150 yr.
Parameters: the seven of the uncertainty analysis (rpwork.perturb.FIG4_PARAMS: climate sensitivity,
CO2 permanent fraction, carbon feedback strength, CH4 radiative efficiency, CH4 lifetime, soil carbon
and biochar durability), each moved alone to the low and to the high end of its fig4 range, the
others at their central values (one parameter at a time, over the fig4 ranges). Joint variation of the same
parameters is WP10 (Monte Carlo, Sobol).

Per setting, TH and metric (reporting rule: capped optimum where attainable, otherwise the
uncapped least-cost portfolio and the largest attainable fraction):
  attainability within capacity (coverage), least cost, cooling and cost shares of each measure;
per setting, TH and cap variant: the no-regret set N of eq. 19 (deployed in every alpha*_m and in
alpha_R; alpha_R with caps at 20 and 50 yr only, without caps at every TH, as WP6/WP7) and the cost of
metric ambiguity dC_amb (eq. 17).
Least-cost portfolios in closed form (wp12.closed_form); alpha_R with rpwork.solvers.min_cost
(KKT-checked).

Outputs (results/): robustness.csv (setting x TH x metric), noregret.csv (setting x TH x caps),
robustness_effects.csv (per parameter end: change against the central case), robustness_meta.json.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

import wp12 as W
from rpwork import models as M
from rpwork import perturb as P
from rpwork import solvers as S


def settings():
    """(label, parameter name, end, value) for the central case and every parameter end."""
    out = [("central", "central", "central", 1.0)]
    for p in P.FIG4_PARAMS:
        out.append((f"{p.name}|low", p.name, "low", p.low))
        out.append((f"{p.name}|high", p.name, "high", p.high))
    return out


def model_for(pname, value):
    if pname == "central":
        return W.CASE.model, list(W.CASE.measures)
    p = next(q for q in P.FIG4_PARAMS if q.name == pname)
    return P.apply(W.CASE.model, W.CASE.measures, [p], [value])


def main() -> int:
    t0 = time.time()
    rows, nrows = [], []
    worst_kkt = 0.0
    for label, pname, end, value in settings():
        cm, ms = model_for(pname, value)
        ms_unc = M.without_caps(ms)
        caps = S.caps_of(ms)
        inf = np.full(len(ms), np.inf)
        for h in W.HORIZONS:
            b, B = W.credits_targets(cm, ms, W.CASE.pathway, h)
            opt = {}
            for m in W.METRICS:
                cov = float(np.maximum(b[m], 0.0) @ caps) / B[m]
                a_cap = W.closed_form(ms, b[m], B[m], caps)
                a_unc = W.closed_form(ms_unc, b[m], B[m], inf)
                opt[(m, "capped")], opt[(m, "uncapped")] = a_cap, a_unc
                rep, a = ("capped", a_cap) if a_cap is not None else ("uncapped", a_unc)
                r = dict(setting=label, param=pname, end=end, value=value, horizon_yr=h, metric=m,
                         coverage=cov, attainable=a_cap is not None, reported=rep, B_E=B[m],
                         cost_bn_usd=W.cost(ms, a) / 1e9,
                         cost_capped_bn_usd=W.cost(ms, a_cap) / 1e9 if a_cap is not None else np.nan,
                         cost_uncapped_bn_usd=W.cost(ms, a_unc) / 1e9)
                cs = W.cost_shares(ms, a)
                for n, ai, bi, ci, c in zip(W.NAMES, a, b[m], cs, caps):
                    r[f"b_{n}"] = bi
                    r[f"alpha_{n}_Mt"] = ai / W.MT
                    r[f"cool_share_{n}"] = ai * bi / B[m]
                    r[f"cost_share_{n}"] = ci
                    r[f"at_cap_{n}"] = bool(rep == "capped" and ai >= c * (1 - 1e-6))
                rows.append(r)
            sign = np.all([b[m] > 0 for m in W.METRICS], axis=0)
            for cv in ("capped", "uncapped"):
                mset, up = (ms, caps) if cv == "capped" else (ms_unc, inf)
                att = all(opt[(m, cv)] is not None for m in W.METRICS)
                nr = dict(setting=label, param=pname, end=end, value=value, horizon_yr=h, caps=cv,
                          all_attainable=att, sign_set=",".join(n for n, s in zip(W.NAMES, sign) if s))
                solve_R = att and (cv == "uncapped" or h in W.ROBUST_CAPPED_TH)
                if solve_R and cv == "capped":
                    A = np.array([b[m] / B[m] for m in W.METRICS])
                    tcov, _ = S.max_coverage(A, np.ones(len(W.METRICS)), upper=caps, t_max=10.0)
                    nr["simultaneous_coverage"] = float(tcov)
                    solve_R = tcov >= 1.0
                nr["alpha_R_solved"] = bool(solve_R)
                if solve_R:
                    sol = S.min_cost(mset, [(b[m], B[m]) for m in W.METRICS], upper=up)
                    worst_kkt = max(worst_kkt, float(sol.kkt["stationarity"]))
                    cstar = {m: W.cost(mset, opt[(m, cv)]) for m in W.METRICS}
                    cmin = min(cstar.values())
                    dep = np.all([W.deployed(opt[(m, cv)]) for m in W.METRICS] + [W.deployed(sol.alpha)], axis=0)
                    N = [n for n, d in zip(W.NAMES, dep) if d]
                    nr.update(C_R_bn_usd=sol.cost / 1e9, min_C_star_bn_usd=cmin / 1e9,
                              argmin_metric=min(cstar, key=cstar.get), dC_amb_rel=(sol.cost - cmin) / cmin,
                              N=",".join(N), N_size=len(N), N_equals_sign_set=(",".join(N) == nr["sign_set"]),
                              **{f"alpha_R_{n}_Mt": x / W.MT for n, x in zip(W.NAMES, sol.alpha)})
                nrows.append(nr)
        print(f"  {label:40s} done ({time.time() - t0:.0f} s)", flush=True)
    df, nr = pd.DataFrame(rows), pd.DataFrame(nrows)
    df.to_csv(W.OUT / "robustness.csv", index=False)
    nr.to_csv(W.OUT / "noregret.csv", index=False)

    # change of each parameter end against the central case
    cen = df[df.setting == "central"].set_index(["horizon_yr", "metric"])
    ncen = nr[nr.setting == "central"].set_index(["horizon_yr", "caps"])
    eff = []
    for (label, pname, end), g in df[df.setting != "central"].groupby(["setting", "param", "end"], sort=False):
        for _, r in g.iterrows():
            c = cen.loc[(r.horizon_yr, r.metric)]
            share_tv = 0.5 * sum(abs(r[f"cool_share_{n}"] - c[f"cool_share_{n}"]) for n in W.NAMES)
            e = dict(setting=label, param=pname, end=end, horizon_yr=r.horizon_yr, metric=r.metric,
                     coverage=r.coverage, coverage_central=c.coverage,
                     attainable=r.attainable, attainable_central=c.attainable,
                     attainability_changed=bool(r.attainable != c.attainable),
                     reported=r.reported, reported_central=c.reported,
                     cost_rel_change=(r.cost_bn_usd / c.cost_bn_usd - 1.0) if r.reported == c.reported else np.nan,
                     cost_uncapped_rel_change=r.cost_uncapped_bn_usd / c.cost_uncapped_bn_usd - 1.0,
                     cool_share_tv=share_tv if r.reported == c.reported else np.nan)
            for cv in ("capped", "uncapped"):
                q = nr[(nr.setting == label) & (nr.horizon_yr == r.horizon_yr) & (nr.caps == cv)].iloc[0]
                qc = ncen.loc[(r.horizon_yr, cv)]
                e[f"N_{cv}"] = q.get("N", np.nan)
                e[f"N_{cv}_central"] = qc.get("N", np.nan)
                both = bool(q.alpha_R_solved) and bool(qc.alpha_R_solved)
                e[f"N_{cv}_changed"] = (q.N != qc.N) if both else np.nan
            eff.append(e)
    ef = pd.DataFrame(eff)
    ef.to_csv(W.OUT / "robustness_effects.csv", index=False)

    meta = dict(n_settings=len(settings()), seconds=time.time() - t0, max_kkt_alpha_R=worst_kkt,
                attainability_changes=[f"{r.setting} {r.metric} {r.horizon_yr:.0f}: {r.coverage_central:.3f} -> "
                                       f"{r.coverage:.3f}" for _, r in ef[ef.attainability_changed].iterrows()],
                max_abs_cost_rel_change=float(np.nanmax(np.abs(ef.cost_rel_change))),
                N_changes_capped=sorted(set(f"{r.setting} {r.horizon_yr:.0f}" for _, r in ef.iterrows()
                                            if r.N_capped_changed is True)),
                N_changes_uncapped=sorted(set(f"{r.setting} {r.horizon_yr:.0f}" for _, r in ef.iterrows()
                                              if r.N_uncapped_changed is True)))
    W.write_json(W.OUT / "robustness_meta.json", meta)
    piv = ef.pivot_table(index=["param", "end"], columns="metric", values="cost_rel_change",
                         aggfunc=lambda x: x.abs().max())
    print("max |relative cost change| over TH (same reporting rule as central):")
    print(piv.round(3).to_string())
    print(meta)
    print("robustness done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
