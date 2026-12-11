"""WP5: metrics, targets and per-unit compensation of the agricultural case (Methods).

Baseline agricultural case (rpwork.models.agriculture_case:
pathway, measures, unit costs and caps unchanged; direct methane removal on CH4_gas), AR6M with
non-fossil methane (main) and gas-only methane (sensitivity). All measures deployed at t = 0
(static problems).

For TH in {20, 30, 50, 75, 100, 120, 150} and m in {CRF, dT, CT}:
  B_{E,m}(TH)        metric-m effect of the pathway, total and per gas (CH4, N2O)
  b_{i,m}(TH)        metric-m compensation of one unit of measure i
  alpha^{(s)}_{i,m}  = B^{(s)}_{E,m} / b_{i,m}, per gas s and for the whole pathway;
                     undefined (NaN) where b_{i,m} <= 0 (attainability)
  coverage_m         = sum_i max(b_{i,m}, 0) cap_i / B_{E,m}: neutrality within capacity iff >= 1
Outputs (results/): targets.csv, credits.csv, compensation_ratios.csv, attainability.csv,
compare_wp1.json, wp5.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rpwork import AR6M
from rpwork import metrics as Mt
from rpwork import models as M
from rpwork.env import CORRECTION

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
HORIZONS = (20.0, 30.0, 50.0, 75.0, 100.0, 120.0, 150.0)
CH4_CASES = ("non_fossil", "gas_only")
WP1_FILE = CORRECTION / "results" / "metric_attainability.json"


def run(ch4: str):
    case = M.agriculture_case(ch4=ch4)
    cm, p, ms = case.model, case.pathway, case.measures
    by_gas = {s: M.species_pathway(p, [s]) for s in p.species()}
    caps = np.array([m.max_scale for m in ms])
    t_rows, c_rows, a_rows, r_rows = [], [], [], []
    for h in HORIZONS:
        for m in Mt.METRICS:
            be = Mt.target(cm, p, m, h)
            be_s = {s: Mt.target(cm, ps, m, h) for s, ps in by_gas.items()}
            b = np.array([Mt.credit(cm, iv, m, h) for iv in ms])
            key = dict(ch4=ch4, horizon_yr=h, metric=m, unit=Mt.UNITS[m])
            t_rows.append(dict(key, B_E=be, **{f"B_E_{s}": v for s, v in be_s.items()},
                               gas_sum_check=sum(be_s.values()) / be - 1.0))
            psi = Mt.co2_pulse_effect(cm, m, h)
            for iv, bi in zip(ms, b):
                c_rows.append(dict(key, measure=iv.name, b=bi, b_over_co2_pulse=bi / psi, negative=bool(bi <= 0)))
                for s, v in list(be_s.items()) + [("pathway", be)]:
                    r_rows.append(dict(key, measure=iv.name, gas=s,
                                       alpha=v / bi if bi > 0 else np.nan))
            avail = float(np.maximum(b, 0) @ caps)
            neg = [iv.name for iv, bi in zip(ms, b) if bi <= 0]
            a_rows.append(dict(key, B_E=be, max_available=avail, coverage=avail / be,
                               attainable=avail >= be, negative_credit=",".join(neg)))
            # consistency with rpwork's own attainability
            att = Mt.MetricPortfolio(cm, ms, p, h, m).attainability()
            assert abs(att["coverage"] / (avail / be) - 1) < 1e-12 and att["negative_credit"] == neg
    return [pd.DataFrame(x) for x in (t_rows, c_rows, a_rows, r_rows)]


def compare_wp1(att: pd.DataFrame) -> dict:
    """model_correction preliminary computation (AR6C, non-fossil, TH 20/50/100/150)."""
    pre = json.loads(WP1_FILE.read_text(encoding="utf-8"))
    out, worst = {}, 0.0
    a = att[att.ch4 == "non_fossil"].set_index(["horizon_yr", "metric"])
    for h, row in pre.items():
        for m, v in row.items():
            r = a.loc[(float(h), m)]
            d = {k: float(r[k2] / v[k] - 1.0) for k, k2 in (("target", "B_E"), ("max_available", "max_available"),
                                                             ("coverage", "coverage"))}
            same_neg = sorted(v["measures_with_negative_credit"]) == sorted(filter(None, r.negative_credit.split(",")))
            out[f"{h}/{m}"] = dict(rel_diff=d, same_negative_set=same_neg)
            worst = max(worst, max(abs(x) for x in d.values()))
    return dict(cells=out, max_rel_diff=worst, all_negative_sets_equal=all(c["same_negative_set"] for c in out.values()))


def main() -> int:
    OUT.mkdir(exist_ok=True)
    parts = [run(c) for c in CH4_CASES]
    names = ("targets", "credits", "attainability", "compensation_ratios")
    frames = {n: pd.concat([p[i] for p in parts], ignore_index=True) for i, n in enumerate(names)}
    for n, df in frames.items():
        df.to_csv(OUT / f"{n}.csv", index=False)
    cmp = compare_wp1(frames["attainability"])
    (OUT / "compare_wp1.json").write_text(json.dumps(cmp, indent=1), encoding="utf-8")
    att = frames["attainability"]
    summary = dict(
        coverage={c: att[att.ch4 == c].pivot(index="metric", columns="horizon_yr", values="coverage")
                  .round(4).to_dict("index") for c in CH4_CASES},
        negative={c: {f"{r.metric}/{r.horizon_yr:g}": r.negative_credit for r in att[att.ch4 == c].itertuples()
                      if r.negative_credit} for c in CH4_CASES},
        max_gas_sum_error=float(frames["targets"].gas_sum_check.abs().max()),
        wp1_max_rel_diff=cmp["max_rel_diff"], wp1_negative_sets_equal=cmp["all_negative_sets_equal"])
    (OUT / "wp5.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    pv = att[att.ch4 == "non_fossil"].pivot(index="metric", columns="horizon_yr", values="coverage")
    print(pv.round(3).to_string())
    print("  negative credit:", summary["negative"]["non_fossil"])
    print(f"  vs WP1 preliminary: max rel diff {cmp['max_rel_diff']:.1e}, negative sets equal: {cmp['all_negative_sets_equal']}")
    print("wp5 done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
