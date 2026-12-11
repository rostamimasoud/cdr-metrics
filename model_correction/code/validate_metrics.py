"""Validate the AR6-consistent model against official AR6 metrics (tier-1 validation).

Three columns are compared with the published AR6 values:
  upstream   - pinned upstream cipo model, unchanged (the WP1 baseline);
  corrected  - AR6ConsistentModel, every term in closed form;
  ar6_grid   - AR6ConsistentModel with the carbon-cycle term recomputed by the
               official 0.1-yr scheme (gasser.py), to show that the remaining
               gap to the published table is that scheme's step error.
Also checks each term of methane against the official response-function file.

Writes results/metric_validation.csv and results/component_check.csv.
Exit code 1 if the corrected model misses a validation threshold on the nine
metrics WP1 checked (GWP20/100 and GTP100 of CH4, CH4_fossil, N2O).
"""
import csv
import sys

import _env  # noqa: F401
import numpy as np
from cipo import AR6

from ar6_consistent import AR6C, AR6_TABLE

LIMIT = {"GWP": 2.0, "GTP": 5.0, "AGWP": 2.0, "AGTP": 5.0}
WP1_NINE = {("GWP", g, h) for g in ("CH4", "CH4_fossil", "N2O") for h in (20, 100)} | {
    ("GTP", g, 100) for g in ("CH4", "CH4_fossil", "N2O")
}
DT = 0.1
GRID = np.arange(0.0, 500.0 + DT / 2, DT)


def ar6_grid_feedback(model, gas):
    """AGWP_cc and AGTP_cc on GRID by the official gasser.py scheme."""
    fb = model.feedback
    own_T = model.own_rf_kernel(gas).conv(model.thermal.kernel()).eval(GRID)
    co2 = model.rf_kernel("CO2")
    agwp_co2 = co2.definite(GRID)
    agtp_co2 = co2.conv(model.thermal.kernel()).eval(GRID)
    a, tau = np.array(fb.a), np.array(fb.tau)
    r = np.zeros_like(GRID)
    r[0] = a.sum() / DT
    for ai, ti in zip(a, tau):
        r -= ai / ti * np.exp(-GRID / ti)
    flux = np.convolve(own_T * fb.gamma_kg_co2, r)[: GRID.size] * DT
    agwp_cc = np.convolve(flux, agwp_co2)[: GRID.size] * DT
    agtp_cc = np.convolve(flux, agtp_co2)[: GRID.size] * DT
    return agwp_cc, agtp_cc


def metric(model, kind, gas, h, grid_fb=None):
    if kind in ("AGWP", "GWP"):
        absolute = float(model.agwp(gas, h))
        denom = float(model.agwp("CO2", h))
        k = 0
    else:
        absolute = float(model.agtp(gas, h))
        denom = float(model.agtp("CO2", h))
        k = 1
    if grid_fb is not None and gas != "CO2":
        fb = model.feedback_rf(gas)
        exact = float(fb.definite(h)) if k == 0 else float(fb.conv(model.thermal.kernel()).eval(h))
        absolute += grid_fb[gas][k][int(round(h / DT))] - exact
    return absolute if kind.startswith("A") else absolute / denom


def component_check(model):
    """Each methane term against IPCC-WG1/Chapter-7 response functions."""
    c = np.genfromtxt(_env.REF / "AR6_ch4_co2_response_functions.csv", delimiter=",", comments="#")
    e = np.genfromtxt(_env.REF / "AR6_ch4_extra_response_functions.csv", delimiter=",", comments="#")
    T = model.thermal.kernel()
    terms = {
        "CO2": (model.rf_kernel("CO2"), c[:, 2], c[:, 3]),
        "CH4 own forcing": (model.own_rf_kernel("CH4"), c[:, 6], c[:, 7]),
        "CH4 fossil oxidation CO2": (model.oxidation_rf("CH4_fossil"), e[:, 2], e[:, 5]),
        "CH4 non-fossil carbon (oxidation - uptake)": (model.oxidation_rf("CH4"), e[:, 3], e[:, 6]),
    }
    rows = []
    for name, (kern, ref_agwp, ref_agtp) in terms.items():
        for h in (20, 50, 100, 500):
            i = h * 10
            vw, vt = float(kern.definite(h)), float(kern.conv(T).eval(h))
            rows.append(dict(term=name, horizon_yr=h,
                             AGWP=f"{vw:.4g}", AGWP_official=f"{ref_agwp[i]:.4g}",
                             AGWP_diff_pct=f"{100 * (vw / ref_agwp[i] - 1):+.2f}",
                             AGTP=f"{vt:.4g}", AGTP_official=f"{ref_agtp[i]:.4g}",
                             AGTP_diff_pct=f"{100 * (vt / ref_agtp[i] - 1):+.2f}"))
    return rows


def write(rows, name):
    with (_env.OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    upstream, fixed = AR6(), AR6C()
    grid_fb = {g: ar6_grid_feedback(fixed, g) for g in ("CH4", "CH4_fossil", "N2O")}
    rows, fails = [], 0
    for key, ref in AR6_TABLE.items():
        kind, gas, h = key
        vals = {
            "upstream": metric(upstream, kind, gas, h),
            "corrected": metric(fixed, kind, gas, h),
            "ar6_grid": metric(fixed, kind, gas, h, grid_fb),
        }
        row = dict(metric=kind, gas=gas, horizon_yr=h, AR6_published=ref)
        for k, v in vals.items():
            row[k] = f"{v:.5g}"
            row[k + "_err_pct"] = f"{100 * (v / ref - 1):+.2f}"
        row["limit_pct"] = LIMIT[kind]
        row["in_WP1_nine"] = key in WP1_NINE
        row["corrected_pass"] = abs(100 * (vals["corrected"] / ref - 1)) <= LIMIT[kind]
        row["ar6_grid_pass"] = abs(100 * (vals["ar6_grid"] / ref - 1)) <= LIMIT[kind]
        fails += key in WP1_NINE and not row["corrected_pass"]
        rows.append(row)
    write(rows, "metric_validation.csv")
    comp = component_check(fixed)
    write(comp, "component_check.csv")
    print(f"{'metric':5s}{'gas':11s}{'H':>4s} {'AR6':>8s} | {'upstream':>16s} | {'corrected':>16s} | {'ar6_grid':>16s}")
    for r in rows:
        print(f"{r['metric']:5s}{r['gas']:11s}{r['horizon_yr']:>4d} {r['AR6_published']:>8g} | "
              f"{r['upstream']:>8s} {r['upstream_err_pct']:>7s} | {r['corrected']:>8s} {r['corrected_err_pct']:>7s} | "
              f"{r['ar6_grid']:>8s} {r['ar6_grid_err_pct']:>7s}  {'*' if r['in_WP1_nine'] else ' '}")
    print("\ncomponent check (largest |diff|, %):")
    for name in dict.fromkeys(r["term"] for r in comp):
        sub = [r for r in comp if r["term"] == name]
        print(f"  {name:45s} AGWP {max(abs(float(r['AGWP_diff_pct'])) for r in sub):.2f}  "
              f"AGTP {max(abs(float(r['AGTP_diff_pct'])) for r in sub):.2f}")
    up_pass = sum(abs(float(r["upstream_err_pct"])) <= r["limit_pct"] for r in rows if r["in_WP1_nine"])
    fx_pass = sum(r["corrected_pass"] for r in rows if r["in_WP1_nine"])
    print(f"\nWP1 nine metrics within Oct23 limits: upstream {up_pass}/9, corrected {fx_pass}/9")
    print(f"all {len(rows)} entries: corrected {sum(r['corrected_pass'] for r in rows)}, ar6_grid {sum(r['ar6_grid_pass'] for r in rows)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
