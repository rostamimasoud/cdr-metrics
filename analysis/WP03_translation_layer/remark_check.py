"""Where the two CRF ranges of the storage-by-metric remark come from.

A first estimate gave 0.89-1.20, taken from the six example stores of
an independent earlier check at TH = 20, 50, 100, 500 yr.
The full WP2 grid gives 0.88-1.25 (four storage families, mean storage
1-1000 yr, nine horizons 20-500 yr). This script recomputes the six examples with
the current model (rpwork) and locates the minimum and maximum of the full grid.
Writes results/remark_range_check.json.
"""
from __future__ import annotations

import json
import sys

import pandas as pd
from cipo.profiles import Afforestation, DelayedPulse, ExponentialRelease, LinearRelease

import wp3 as C
from rpwork import translation as T
from rpwork.gases import atlas_model, load_gases

HS = (20.0, 50.0, 100.0, 500.0)
#: the stores of that earlier check, verbatim; permanent removal omitted (ratio 1 by definition)
EXAMPLES = {
    "first-order 25 yr": ExponentialRelease(tau=25.0),
    "first-order 100 yr": ExponentialRelease(tau=100.0),
    "fixed-term 55 yr": DelayedPulse(tau=55.0),
    "constant-rate 2x60 yr": LinearRelease(release_time=120.0),
    "afforestation": Afforestation(tau_growth=28.0, tau_disturbance=160.0),
}
#: CRF/CT as printed by that earlier check (3 decimals)
WP1_PRINTED = {
    "first-order 25 yr": (1.061, 1.074, 1.105, 1.203), "first-order 100 yr": (1.016, 1.022, 1.036, 1.158),
    "fixed-term 55 yr": (1.000, 1.000, 1.104, 1.202), "constant-rate 2x60 yr": (1.015, 1.025, 1.059, 1.197),
    "afforestation": (0.885, 0.962, 0.990, 1.107)}


def main() -> int:
    m = atlas_model(load_gases())
    ex, worst = {}, 0.0
    for name, iv in EXAMPLES.items():
        r = T.storage_factor(m, iv, HS, "CRF") / T.storage_factor(m, iv, HS, "CT")
        ex[name] = {f"TH{int(h)}": float(v) for h, v in zip(HS, r)}
        worst = max(worst, max(abs(round(float(v), 3) - p) for v, p in zip(r, WP1_PRINTED[name])))
    vals = [v for d in ex.values() for v in d.values()]
    st = pd.read_csv(C.OUT / "storage_by_metric.csv")
    s = st[st.family.isin(C.FAMILIES) & st.store_exists]
    lo, hi = s.loc[s.ratio_CRF.idxmin()], s.loc[s.ratio_CRF.idxmax()]
    loc = lambda r: dict(family=r.family, tau_bar_yr=float(r.tau_bar_yr), horizon_yr=float(r.horizon_yr),
                         ratio_CRF=float(r.ratio_CRF))
    out = dict(examples_current_model=ex, examples_range=[min(vals), max(vals)],
               examples_max_abs_diff_to_wp1_printed=worst,
               full_grid_min=loc(lo), full_grid_max=loc(hi),
               full_grid_cells=int(len(s)))
    (C.OUT / "remark_range_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0 if worst <= 1e-3 else 1


if __name__ == "__main__":
    sys.exit(main())
