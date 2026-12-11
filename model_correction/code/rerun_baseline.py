"""Re-run the WP1 headline results with the AR6-consistent model.

Cases
  upstream       pinned upstream model (the WP1 baseline as published)
  fix_gas_only   corrected CO2 kernel (no double-counted feedback), methane
                 emissions as gas only: isolates correction 1
  fix_ar6        corrected CO2 kernel + AR6 Table 7.15 non-fossil methane
                 carbon accounting (net -0.69 kg CO2 per kg CH4).
                 MAIN CASE from 2026-11-13; fix_gas_only is the sensitivity.
Direct methane removal uses the gas-only methane response in both fixed cases.

Writes results/compensation_ratios_compare.csv, results/agriculture_compare.csv and
results/agriculture_compare.json. Upstream files are not touched.
"""
import csv
import dataclasses
import json

import _env  # noqa: F401
import numpy as np
from cipo import AR6, EmissionPathway, PermanentRemoval, Portfolio
from cipo.profiles import ExponentialRelease, SpeciesRemoval
from cipo.threshold import compensation_ratio
from scenarios import GT, REPRESENTATIVE, UNIT_COSTS, agriculture_measures, agriculture_pathway

from ar6_consistent import AR6C


def cases():
    base = agriculture_pathway()
    gas_only = EmissionPathway({"CH4_gas": base.emissions["CH4"], "N2O": base.emissions["N2O"]},
                               "Agricultural sector, CH4 gas only")
    return {
        "upstream": (AR6(), base, "CH4", "CH4"),
        "fix_gas_only": (AR6C(), gas_only, "CH4_gas", "CH4_gas"),
        "fix_ar6": (AR6C(), base, "CH4", "CH4_gas"),
    }


def measures_for(removal_species):
    out = []
    for m in agriculture_measures(convex=True):
        if isinstance(m, SpeciesRemoval):
            m = dataclasses.replace(m, species=removal_species)
        out.append(m)
    return out


def compensation_table():
    rows = []
    stores = [(n, ExponentialRelease(tau=t)) for n, t in sorted(REPRESENTATIVE.items(), key=lambda kv: kv[1])]
    stores.append(("Permanent removal", PermanentRemoval()))
    for case, (cm, _, ch4, _) in cases().items():
        for name, iv in stores:
            row = {"case": case, "measure": name}
            for label, sp in (("CH4", ch4), ("N2O", "N2O")):
                for h in (20.0, 100.0, 500.0):
                    row[f"alpha_{label}_TH{h:g}"] = float(compensation_ratio(cm, iv, sp, h))
            rows.append(row)
    return rows


def solve(cm, pathway, removal, horizon):
    ms = measures_for(removal)
    p = Portfolio(cm, ms, pathway, horizon=horizon)
    r = p.minimise_cost(neutral=True)
    b, be = p.cooling_vector(), p.cumulative_warming()
    names = p.names
    beccs = names.index("beccs")
    perm_cost = be / b[beccs] * UNIT_COSTS["beccs"] / 1000.0
    cooling = r.alpha * b
    return {
        "horizon_yr": horizon,
        "success": bool(r.success),
        "target_K_yr": float(be),
        "cost_usd": float(r.cost),
        "permanent_only_cost_usd": float(perm_cost),
        "saving_vs_permanent_pct": float(100 * (1 - r.cost / perm_cost)),
        "deploy_Gt": {n: float(a / GT) for n, a in zip(names, r.alpha)},
        "cooling_share": {n: float(c / cooling.sum()) for n, c in zip(names, cooling)},
        "cooling_per_unit_K_yr_per_kg": {n: float(x) for n, x in zip(names, b)},
        "neutrality_rel_residual": float(abs(r.neutrality_residual) / be),
    }


def main():
    comp = compensation_table()
    with (_env.OUT / "compensation_ratios_compare.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(comp[0]))
        w.writeheader()
        w.writerows({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()} for r in comp)

    results = {}
    for case, (cm, pathway, _, removal) in cases().items():
        results[case] = {f"{h:g}": solve(cm, pathway, removal, h) for h in (20.0, 50.0, 100.0)}
    (_env.OUT / "agriculture_compare.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    flat = []
    for case, by_h in results.items():
        for h, r in by_h.items():
            row = {"case": case, "horizon_yr": h, "success": r["success"], "target_K_yr": r["target_K_yr"],
                   "cost_trillion_usd": r["cost_usd"] / 1e12,
                   "permanent_only_trillion_usd": r["permanent_only_cost_usd"] / 1e12,
                   "saving_pct": r["saving_vs_permanent_pct"]}
            row.update({"deploy_Gt_" + k: v for k, v in r["deploy_Gt"].items()})
            row.update({"cooling_share_" + k: v for k, v in r["cooling_share"].items()})
            flat.append(row)
    with (_env.OUT / "agriculture_compare.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()} for r in flat)

    # Published compensation-ratio benchmark (SI table): CH4, TH = 100 yr,
    # first-order release with decay parameter 20 and 100 yr (mean storage = parameter / 3).
    he = {"published": {"20": 498.0, "100": 101.0}}
    for case, (cm, _, ch4, _) in cases().items():
        he[case] = {f"{d:g}": float(compensation_ratio(cm, ExponentialRelease(tau=d / 3.0), ch4, 100.0))
                    for d in (20.0, 100.0)}
    (_env.OUT / "published_benchmark.json").write_text(json.dumps(he, indent=2), encoding="utf-8")
    print("Published benchmark, CH4 TH=100 (published 498 / 101):")
    for case in cases():
        v = he[case]
        print(f"  {case:13s} {v['20']:6.1f} ({100 * (v['20'] / 498 - 1):+.1f}%)  {v['100']:6.1f} ({100 * (v['100'] / 101 - 1):+.1f}%)")

    print("\ncompensation ratios, kg CO2 per kg gas (exponential release with mean storage tau):")
    for r in comp:
        print(f"  {r['case']:13s} {r['measure']:18s} CH4 20/100/500: {r['alpha_CH4_TH20']:7.1f} {r['alpha_CH4_TH100']:7.1f} "
              f"{r['alpha_CH4_TH500']:7.1f}   N2O: {r['alpha_N2O_TH20']:7.1f} {r['alpha_N2O_TH100']:7.1f} {r['alpha_N2O_TH500']:7.1f}")
    print("\nagricultural least-cost portfolio:")
    for case, by_h in results.items():
        for h, r in by_h.items():
            d = r["deploy_Gt"]
            print(f"  {case:13s} TH={h:>3s} ok={r['success']!s:5s} B_E={r['target_K_yr']:.4f} K yr  cost={r['cost_usd']/1e12:.3f} T$  "
                  f"perm={r['permanent_only_cost_usd']/1e12:.3f} T$  saving={r['saving_vs_permanent_pct']:.1f}%  "
                  + " ".join(f"{k[:5]}={v:.2f}" for k, v in d.items()))


if __name__ == "__main__":
    main()
