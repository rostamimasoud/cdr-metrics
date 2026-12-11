"""WP12 step 3: validation tier 6, policy benchmark.

(a) tier6_gwp100.csv: translated ratios alpha_GWP = GWP100_s D_i(100) (Definition 3) for every
    agricultural measure and gas with the GWP100 values of AR5 (28 CH4, 265 N2O: the values required
    under the enhanced transparency framework, UNFCCC 2018 annex para. 37; AR5 Table 8.7 "No cc fb"),
    of AR6 (27.0 non-fossil CH4, 273 N2O; Table 7.15) and of the AR6-consistent model, each against
    the exact compensation ratio alpha = iGTP_s D_i of the AR6-consistent model (Theorem 1).
    The gas error eps = GWP100_s / iGTP_s(100) - 1 is the same for every measure (Corollary 1).
(b) ar5_validation.csv: an AR5-configured model against AR5 WGI Chapter 8:
      thermal response   Boucher and Reddy (2008), cipo AR5_THERMAL (8.SM Table 8.SM.9)
      CO2                Joos et al. (2013) IRF (Table 8.SM.10; cipo CarbonCycle default),
                         A = 1.7517e-15 W m-2 kg-1 (8.SM.11.3.1)
      CH4                RE 3.63e-4 W m-2 ppb-1 x (1 + f1 + f2), f1 = 0.5, f2 = 0.15 (8.SM.11.3.2),
                         perturbation lifetime 12.4 yr (Table 8.A.1)
      N2O                RE 3.00e-3 W m-2 ppb-1, lifetime 121 yr, minus the CH4 reduction of
                         0.36 molecules per molecule N2O at (1 + f1 + f2) A_CH4 (8.SM.11.3.3, eq.
                         8.SM.20)
      no climate-carbon feedback for non-CO2 gases (Table 8.7 "No cc fb", Table 8.A.1)
    References: Table 8.A.1 absolute metrics (three significant figures) and Table 8.7 GWP/GTP
    (integers). Limits as validation tier 1: 2 % for GWP/AGWP, 5 % for GTP/AGTP; for an integer
    table value the half unit of rounding is allowed in addition (GTP100 of CH4 is 4). AR5 values
    from the text of AR5 WGI Chapter 8 and its supplementary material.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import wp12 as W
from cipo.climate import AR5_THERMAL, MOLAR_MASS, CarbonCycle, ClimateModel, Species, ppb_to_kg
from rpwork import translation as T

GWP100 = {"AR5": {"CH4": 28.0, "N2O": 265.0}, "AR6": {"CH4": 27.0, "N2O": 273.0}}

AR5_A_CO2 = 1.7517e-15                       # W m-2 kg-1, 8.SM.11.3.1
AR5_RE_PPB = {"CH4": 3.63e-4, "N2O": 3.00e-3}  # W m-2 ppb-1, Table 8.A.1
AR5_TAU = {"CH4": 12.4, "N2O": 121.0}        # yr, Table 8.A.1 (perturbation lifetimes)
F1, F2 = 0.5, 0.15                           # 8.SM.11.3.2
N2O_CH4_MOLECULES = 0.36                     # 8.SM.11.3.3

#: AR5 Table 8.A.1 (CO2 includes the carbon-cycle response; no climate feedback for the others)
#: and Table 8.7 "No cc fb" rows. (quantity, gas, horizon, value, source, integer table value)
AR5_REF = [
    ("AGWP", "CO2", 20, 2.49e-14, "Table 8.A.1", False), ("AGWP", "CO2", 100, 9.17e-14, "Table 8.A.1", False),
    ("AGTP", "CO2", 20, 6.84e-16, "Table 8.A.1", False), ("AGTP", "CO2", 50, 6.17e-16, "Table 8.A.1", False),
    ("AGTP", "CO2", 100, 5.47e-16, "Table 8.A.1", False),
    ("AGWP", "CH4", 20, 2.09e-12, "Table 8.A.1", False), ("AGWP", "CH4", 100, 2.61e-12, "Table 8.A.1", False),
    ("AGTP", "CH4", 20, 4.62e-14, "Table 8.A.1", False), ("AGTP", "CH4", 50, 8.69e-15, "Table 8.A.1", False),
    ("AGTP", "CH4", 100, 2.34e-15, "Table 8.A.1", False),
    ("AGWP", "N2O", 20, 6.58e-12, "Table 8.A.1", False),
    ("AGTP", "N2O", 20, 1.89e-13, "Table 8.A.1", False), ("AGTP", "N2O", 50, 1.74e-13, "Table 8.A.1", False),
    ("AGTP", "N2O", 100, 1.28e-13, "Table 8.A.1", False),
    ("GWP", "CH4", 20, 84.0, "Table 8.7", True), ("GWP", "CH4", 100, 28.0, "Table 8.7", True),
    ("GTP", "CH4", 20, 67.0, "Table 8.7", True), ("GTP", "CH4", 100, 4.0, "Table 8.7", True),
    ("GWP", "N2O", 20, 264.0, "Table 8.7", True), ("GWP", "N2O", 100, 265.0, "Table 8.7", True),
    ("GTP", "N2O", 20, 277.0, "Table 8.7", True), ("GTP", "N2O", 100, 234.0, "Table 8.7", True),
]


def ar5_model() -> ClimateModel:
    a_ch4 = AR5_RE_PPB["CH4"] / ppb_to_kg("CH4") * (1.0 + F1 + F2)
    a_n2o = AR5_RE_PPB["N2O"] / ppb_to_kg("N2O") \
        - N2O_CH4_MOLECULES * a_ch4 * MOLAR_MASS["CH4"] / MOLAR_MASS["N2O"]
    src = "IPCC AR5 WGI Ch.8 SM 8.SM.11, Table 8.A.1"
    species = {"CO2": Species("CO2", AR5_A_CO2, None, 0.0, "CO$_2$", src),
               "CH4": Species("CH4", a_ch4, AR5_TAU["CH4"], 0.0, "CH$_4$", src),
               "N2O": Species("N2O", a_n2o, AR5_TAU["N2O"], 0.0, "N$_2$O", src)}
    return ClimateModel(AR5_THERMAL, CarbonCycle(), species, feedback=None)


def ar5_validation() -> pd.DataFrame:
    cm = ar5_model()
    f = {"AGWP": cm.agwp, "AGTP": cm.agtp, "GWP": cm.gwp, "GTP": cm.gtp}
    rows = []
    for q, s, h, ref, src, integer in AR5_REF:
        got = float(f[q](s, float(h)))
        lim = 0.05 if "GTP" in q else 0.02
        tol = lim * abs(ref) + (0.5 if integer else 0.0)
        rows.append(dict(quantity=f"{q}{h}", gas=s, model=got, reference=ref, source=src,
                         rel_error=got / ref - 1.0, limit=lim, integer_table_value=integer,
                         within=abs(got - ref) <= tol))
    return pd.DataFrame(rows)


def tier6() -> pd.DataFrame:
    cm, h = W.CASE.model, 100.0
    rows = []
    for iv in W.CASE.measures:
        d = float(T.storage_factor(cm, iv, h, "CT"))
        for s in (("CH4",) if iv.name == "methane_removal" else W.GASES):
            ig = float(T.gas_factor(cm, s, h, "iGTP"))
            gm = float(T.gas_factor(cm, s, h, "GWP"))
            alpha = float(T.compensation_ratio(cm, iv, s, h))
            r = dict(measure=iv.name, gas=s, horizon_yr=h, D_i=d, iGTP=ig, alpha=alpha,
                     GWP100_model=gm, alpha_GWP_model=gm * d, eps_model=gm / ig - 1.0)
            for v, g in GWP100.items():
                r[f"GWP100_{v}"] = g[s]
                r[f"alpha_GWP_{v}"] = g[s] * d
                r[f"eps_{v}"] = g[s] / ig - 1.0
            rows.append(r)
    return pd.DataFrame(rows)


def main() -> int:
    v = ar5_validation()
    v.to_csv(W.OUT / "ar5_validation.csv", index=False)
    t = tier6()
    t.to_csv(W.OUT / "tier6_gwp100.csv", index=False)
    print(v[["quantity", "gas", "model", "reference", "source", "rel_error", "within"]].to_string())
    print(t.drop_duplicates("gas")[["gas", "iGTP", "GWP100_model", "eps_model", "GWP100_AR5", "eps_AR5",
                                    "GWP100_AR6", "eps_AR6"]].round(4).to_string())
    print(t[["measure", "gas", "D_i", "alpha", "alpha_GWP_AR5", "alpha_GWP_AR6"]].round(3).to_string())
    print("validation done")
    return 0 if bool(v.within.all()) else 1


if __name__ == "__main__":
    sys.exit(main())
