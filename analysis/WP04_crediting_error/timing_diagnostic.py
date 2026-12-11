"""WP4 diagnostic (not a WP4 result; a diagnostic only): how much of the
crediting error comes from deploying every measure at t = 0 (option A)?

Under option A the rule portfolio is deployed at t = 0 against a GWP100 target that
counts every tonne emitted in [0, TH]. If permanent removal were instead deployed in
step with emissions (each year's GWP100 CO2-e removed in that year), its IRF effect
would be the cumulative warming of the GWP100 CO2-equivalent pathway itself, so

    E_CT(co-temporal, permanent) = CT(TH) of [sum_s GWP100_s E_s(t) as CO2] / B_E,CT(TH),

which is exactly 1 for a CO2-only sector and differs from 1 only through the gas
metric. Compared with E_CT(t = 0, permanent) = T_rule / (B_E / Psi) (crediting_error
target_factor). Output: results/timing_diagnostic.csv.
"""
from __future__ import annotations

import sys

import pandas as pd
from cipo import EmissionPathway

import nz_data as D
import wp4 as W
from rpwork import AR6M
from rpwork import crediting as K
from rpwork import metrics as Mt


def co2e_pathway(p: EmissionPathway, gwp: str) -> EmissionPathway:
    sig = None
    for s, e in p.emissions.items():
        x = e.scaled(K.GWP100[gwp][s])
        sig = x if sig is None else sig + x
    return EmissionPathway({"CO2": sig}, p.name + " [GWP100 CO2-e]")


def main() -> int:
    cm = AR6M()
    rows = []
    for sector in W.SECTORS:
        for sc in D.scenarios(sector):
            p = D.sector_pathway(sector, sc)
            pe = {g: co2e_pathway(p, g) for g in K.GWP_SETS}
            for h in W.HORIZONS:
                be = Mt.target(cm, p, "CT", h)
                psi = float(cm.iagtp("CO2", h))
                r = dict(sector=sector, scenario=sc, horizon_yr=h)
                for g in K.GWP_SETS:
                    r[f"E_perm_t0_{g}"] = K.target(p, h, g) / (be / psi)
                    r[f"E_perm_cotemporal_{g}"] = Mt.target(cm, pe[g], "CT", h) / be
                rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(W.OUT / "timing_diagnostic.csv", index=False)
    print(df.groupby(["sector", "horizon_yr"])[["E_perm_t0_AR5", "E_perm_cotemporal_AR5"]]
          .agg(["min", "max"]).round(3).to_string())
    print("timing_diagnostic done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
