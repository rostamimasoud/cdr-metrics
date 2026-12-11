"""WP4 step 2: capacity scaling factor k.

k = B_E,CT(100 yr) of the New Zealand agricultural pathway / B_E,CT(100 yr) of
the baseline agricultural pathway, both with AR6M (non-fossil methane, main case).
Every baseline cap (CAPS_AGRICULTURE, DACCS included) is multiplied by the one k,
shared by both sectors and used for every metric, horizon and methane case.

The agricultural pathway differs between the nine SSPs after 2050, so there are
nine candidate ratios. This script reports them all and the attainability each
would give; the adopted choice is recorded in caps_k_confirmed.json.

Outputs: results/caps_k.json, results/caps_k_attainability.csv.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import nz_data as D
import wp4 as W
from rpwork import AR6M
from rpwork import crediting as K
from rpwork import metrics as Mt
from rpwork import models as M

GT = M.GT


def baseline_target(cm) -> float:
    return Mt.target(cm, M.agriculture_case(model=cm).pathway, W.K_METRIC, W.K_HORIZON)


def nz_targets(cm):
    out = {sc: Mt.target(cm, D.sector_pathway("agriculture", sc), W.K_METRIC, W.K_HORIZON)
           for sc in D.scenarios("agriculture")}
    out["held after 2050"] = Mt.target(cm, D.control_pathway("agriculture"), W.K_METRIC, W.K_HORIZON)
    return out


def scaled_caps(k: float) -> dict:
    """Baseline caps x k, Gt CO2 (methane removal Gt CH4)."""
    return {name: float(v) * k for name, v in M.CAPS.items()}


def coverage_rows(k: float, label: str):
    """CT coverage (max credit within caps / target) and current-rule coverage, all TH."""
    rows = []
    for sector in W.SECTORS:
        measures = M.with_caps_scaled(W.measure_list(sector), k)
        caps = np.array([m.max_scale for m in measures])
        for sc in D.scenarios(sector):
            p = D.sector_pathway(sector, sc)
            for ch4 in W.CH4_CASES:
                cm = AR6M(ch4=ch4)
                for h in W.HORIZONS:
                    if ch4 == "gas_only" and sector == "energy":
                        continue
                    mp = Mt.MetricPortfolio(cm, measures, p, h, "CT")
                    att = mp.attainability()
                    row = dict(k_choice=label, k=k, sector=sector, scenario=sc, ch4=ch4, horizon_yr=h,
                               coverage_CT=att["coverage"])
                    if ch4 == "non_fossil":
                        for rule in K.RULES:
                            for g in K.GWP_SETS:
                                c = K.credit_vector_issued(measures, rule, g, h)   # t = 0, by TH
                                row[f"coverage_{rule}_{g}"] = float(c @ caps) / K.target(p, h, g)
                    rows.append(row)
    return rows


def main() -> int:
    W.OUT.mkdir(exist_ok=True)
    cm = AR6M(ch4="non_fossil")
    br = baseline_target(cm)
    nz = nz_targets(cm)
    ratios = {sc: v / br for sc, v in nz.items()}
    ssp = np.array([ratios[s] for s in D.scenarios("agriculture")])
    cands = {"median of the nine SSPs": float(np.median(ssp)),
             "mean of the nine SSPs": float(np.mean(ssp)),
             "minimum (SSP)": float(ssp.min()), "maximum (SSP)": float(ssp.max()),
             "held after 2050 (no SSP)": float(ratios["held after 2050"])}
    # energy for reference: its CT target relative to the baseline agricultural one
    en = Mt.target(cm, D.sector_pathway("energy", "WEM-central"), W.K_METRIC, W.K_HORIZON)
    out = {
        "definition": "k = B_E,CT(100 yr) NZ agriculture / B_E,CT(100 yr) baseline agriculture, AR6M non-fossil",
        "baseline_B_E_CT100_K_yr": br,
        "nz_agriculture_B_E_CT100_K_yr": nz,
        "ratio_by_pathway": ratios,
        "candidates": cands,
        "energy_B_E_CT100_over_baseline_ag": en / br,
        "baseline_caps_Gt": dict(M.CAPS),
        "caps_Gt_by_candidate": {k: scaled_caps(v) for k, v in cands.items()},
    }
    W.write_json(W.K_FILE, out)
    rows = []
    for lab, k in cands.items():
        rows += coverage_rows(k, lab)
    df = pd.DataFrame(rows)
    df.to_csv(W.OUT / "caps_k_attainability.csv", index=False)
    print(f"  baseline ag B_E,CT(100) = {br:.4e} K yr")
    for sc, r in ratios.items():
        print(f"  k[{sc}] = {r:.5f}")
    for lab, k in cands.items():
        print(f"  candidate {lab:28s} k = {k:.5f}")
    print(f"  energy B_E,CT(100) / baseline ag = {en / br:.5f}")
    print("caps done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
