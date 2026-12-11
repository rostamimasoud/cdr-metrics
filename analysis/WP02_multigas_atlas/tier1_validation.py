"""WP2 step 2: tier-1 validation for every gas of AR6 Table 7.SM.7 (Methods, Validation).

For each gas, GWP20/100/500 and GTP50/100 are computed
  closed   - rpwork model, every term in closed form (the model used by the atlas);
  grid     - same, with the Gasser carbon-cycle term recomputed by the official
             0.1-yr scheme of src/ar6/metrics/gasser.py (port in model_correction);
and compared with
  official - the notebook output metrics_supplement.csv (6 figures; ratios of
             absolute metrics, so even GWPs that round to 0.000 can be checked);
  published- Table 7.SM.7 as printed (metrics_supplement_cleaned.csv, 3 figures).
Limits (tier 1): 2 % for GWP, 5 % for GTP.

Also checks the step error itself: the grid feedback term against the closed
form for dt = 0.1, 0.05, 0.025 yr (first-order convergence).

Writes results/tier1_validation.csv, tier1_summary.csv, tier1_step_convergence.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rpwork.env import CORRECTION
from rpwork.gases import load_gases, atlas_model

sys.path.insert(0, str(CORRECTION / "code"))
from validate_metrics import ar6_grid_feedback, DT  # noqa: E402  (official gasser.py port)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
METRICS = [("GWP", 20), ("GWP", 100), ("GWP", 500), ("GTP", 50), ("GTP", 100)]
LIMIT = {"GWP": 0.02, "GTP": 0.05}
LIFETIME_CLASSES = [(0, 1, "< 1 yr"), (1, 20, "1-20 yr"), (20, 200, "20-200 yr"), (200, np.inf, "> 200 yr")]


def absolute(model, gas, kind, h, grid=None):
    f = model.agwp if kind == "GWP" else model.agtp
    v = float(f(gas, h))
    if grid is not None and gas != "CO2":
        fb = model.feedback_rf(gas)
        exact = float(fb.definite(h)) if kind == "GWP" else float(fb.conv(model.thermal.kernel()).eval(h))
        v += grid[0 if kind == "GWP" else 1][int(round(h / DT))] - exact
    return v


def lifetime_class(lt):
    if lt is None:
        return "CO2"
    return next(lab for lo, hi, lab in LIFETIME_CLASSES if lo <= lt < hi)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    gases = load_gases()
    m = atlas_model(gases)
    co2 = next(g for g in gases if g.key == "CO2")
    rows = []
    for g in gases:
        if not g.official:          # CH4 non-fossil / fossil: Table 7.15, checked in WP1
            continue
        grid = ar6_grid_feedback(m, g.key) if g.key != "CO2" else None
        for kind, h in METRICS:
            a = f"A{kind}{h}"
            ref_den = co2.official[a]
            ref = g.official[a] / ref_den
            den = absolute(m, "CO2", kind, h)
            closed = absolute(m, g.key, kind, h) / den
            gridv = absolute(m, g.key, kind, h, grid) / den
            pub = g.published.get(f"{kind}{h}")
            rows.append(dict(
                gas=g.key, name=g.name, category=g.category, lifetime_yr=g.lifetime,
                lifetime_class=lifetime_class(g.lifetime), metric=f"{kind}{h}",
                official=ref, published=pub, closed=closed, grid=gridv,
                closed_err=closed / ref - 1 if ref else np.nan,
                grid_err=gridv / ref - 1 if ref else np.nan,
                published_rounding=(pub / ref - 1) if (pub and ref) else np.nan,
                limit=LIMIT[kind]))
    df = pd.DataFrame(rows)
    df = df[df.gas != "CO2"]
    df["closed_pass"] = df.closed_err.abs() <= df.limit
    df["grid_pass"] = df.grid_err.abs() <= df.limit
    df.to_csv(OUT / "tier1_validation.csv", index=False, float_format="%.6g")

    valid = df.dropna(subset=["closed_err"])
    summ = []
    for (cls, met), sub in valid.groupby(["lifetime_class", "metric"]):
        summ.append(dict(lifetime_class=cls, metric=met, n=len(sub),
                         closed_pass=int(sub.closed_pass.sum()), grid_pass=int(sub.grid_pass.sum()),
                         closed_err_median=sub.closed_err.median(), closed_err_max=sub.closed_err.abs().max(),
                         grid_err_max=sub.grid_err.abs().max()))
    for met, sub in valid.groupby("metric"):
        summ.append(dict(lifetime_class="all", metric=met, n=len(sub),
                         closed_pass=int(sub.closed_pass.sum()), grid_pass=int(sub.grid_pass.sum()),
                         closed_err_median=sub.closed_err.median(), closed_err_max=sub.closed_err.abs().max(),
                         grid_err_max=sub.grid_err.abs().max()))
    sm = pd.DataFrame(summ)
    sm.to_csv(OUT / "tier1_summary.csv", index=False, float_format="%.4g")

    conv = step_convergence(m, ["CH4_gas", "N2O", "HFC-32", "CFC-11", "SF6"])
    conv.to_csv(OUT / "tier1_step_convergence.csv", index=False, float_format="%.5g")

    n_gas = valid.gas.nunique()
    skipped = df[df.closed_err.isna()]
    print(f"gases checked: {n_gas} (+ CH4 non-fossil/fossil, checked in WP1); "
          f"metric values with zero official reference skipped: {len(skipped)}")
    print(sm[sm.lifetime_class == "all"].to_string(index=False))
    print(conv.to_string(index=False))
    return 0


def step_convergence(m, gases, dts=(0.1, 0.05, 0.025)):
    """Grid feedback / closed-form feedback, AGWP_cc(500) and AGTP_cc(100)."""
    T = m.thermal.kernel()
    co2 = m.rf_kernel("CO2")
    rows = []
    for gas in gases:
        fb = m.feedback_rf(gas)
        exact_w, exact_t = float(fb.definite(500.0)), float(fb.conv(T).eval(100.0))
        own_T = m.own_rf_kernel(gas).conv(T)
        for dt in dts:
            G = np.arange(0.0, 500.0 + dt / 2, dt)
            a, tau = np.array(m.feedback.a), np.array(m.feedback.tau)
            r = np.zeros_like(G)
            r[0] = a.sum() / dt
            for ai, ti in zip(a, tau):
                r -= ai / ti * np.exp(-G / ti)
            flux = np.convolve(own_T.eval(G) * m.feedback.gamma_kg_co2, r)[: G.size] * dt
            w = np.convolve(flux, co2.definite(G))[: G.size] * dt
            t = np.convolve(flux, co2.conv(T).eval(G))[: G.size] * dt
            rows.append(dict(gas=gas, dt_yr=dt,
                             agwp_cc500_grid_over_exact=w[int(round(500 / dt))] / exact_w,
                             agtp_cc100_grid_over_exact=t[int(round(100 / dt))] / exact_t))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    sys.exit(main())
