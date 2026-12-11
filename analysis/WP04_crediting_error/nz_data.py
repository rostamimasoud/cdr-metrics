"""WP4 step 1-2: New Zealand data and sector pathways.

Sources (files and SHA-256 in reference_data/NZ/downloads/MANIFEST.json and
reference_data/SSP/downloads/MANIFEST.json):
  * MfE projections to 2050, Emissions-Projections-Dataset-January-2026.xlsx,
    sheet "Domestic data", WEM-central, kt CO2-e (AR5 GWP100); used as published.
  * MfE Inventory 2026 (1990-2024), time-series workbook; only a check of the
    projection's historical part (history is not compensated).
  * IIASA SSP Database V2.0, CMIP6 Emissions (Gidden et al. 2019), R5.2OECD.

Pathway (t = 0 is 2025):
  2025-2050  WEM-central, one node per year. An annual table is represented as
             the piecewise-linear interpolant of its values, as cipo.pathways does
             for inventory data ("Real inventory data arrive as a table of annual
             values. A piecewise linear interpolant ...", cipo.pathways).
  2050-2100  agricultural CH4 only: 2050 WEM value x OECD
             "CMIP6 Emissions|CH4|Agriculture"(year) / (2050), at the SSP decadal
             points, linear in between. All other gases held at 2050 WEM.
  2100-2225  held at the 2100 value to year 200.
Mass from kt CO2-e: CH4 / 28, N2O / 265 (AR5); CO2 as is.

Run as a script: writes results/pathway_nodes.csv, ssp_ratios.csv,
inventory_check.csv and data_check.json.
"""
from __future__ import annotations

import csv
import io
import sys
import zipfile
from functools import lru_cache
from typing import Dict, Optional, Tuple

import numpy as np
import openpyxl
import pandas as pd
from cipo import EmissionPathway
from cipo.pathways import piecewise_linear

import wp4 as W

KT = 1.0e6  # kg per kilotonne


@lru_cache(maxsize=None)
def projection_table() -> pd.DataFrame:
    """Domestic data, the chosen projection only: sector_code, gas_type, year, kt."""
    wb = openpyxl.load_workbook(W.PROJECTIONS_XLSX, read_only=True, data_only=True)
    rows = list(wb["Domestic data"].iter_rows(values_only=True))
    head = list(rows[0])
    df = pd.DataFrame(rows[1:], columns=head)
    assert set(df.ar_code) == {"AR5"}
    df = df[df.projection_scenario_and_range == W.PROJECTION]
    df = df.rename(columns={"emissions_year": "year", "emissions_value_ktco2e": "kt"})
    return df[["sector_code", "gas_type", "year", "kt"]].reset_index(drop=True)


def sector_projection(sector: str) -> Dict[str, pd.Series]:
    """species -> kt CO2-e by year (1990-2050), summed over the sector's codes."""
    spec = W.SECTORS[sector]
    df = projection_table()
    out = {}
    for gas, species in spec["gases"].items():
        s = df[df.sector_code.isin(spec["codes"]) & (df.gas_type == gas)]
        counts = s.groupby("year").size()
        assert (counts == len(spec["codes"])).all(), (sector, gas)
        out[species] = s.groupby("year").kt.sum().astype(float)
    return out


@lru_cache(maxsize=None)
def inventory_table() -> Dict[Tuple[str, str], pd.Series]:
    """(category, sheet) -> kt CO2-e by year 1990-2024, Inventory 2026."""
    wb = openpyxl.load_workbook(W.INVENTORY_XLSX, read_only=True, data_only=True)
    out = {}
    for sheet in ("CO2", "CH4", "N2O"):
        rows = list(wb[sheet].iter_rows(values_only=True))
        hi = next(i for i, r in enumerate(rows) if r and r[0] == "Category code")
        years = [int(y) for y in rows[hi][2:] if y is not None]
        for r in rows[hi + 1:]:
            code = (r[0] or "").strip()
            if code in ("1. Energy", "3. Agriculture") or code.startswith("3.F. "):
                key = (code if not code.startswith("3.F.") else "3.F", sheet)
                out[key] = pd.Series([float(v) for v in r[2:2 + len(years)]], index=years)
    return out


@lru_cache(maxsize=None)
def ssp_table() -> pd.DataFrame:
    """OECD agricultural CH4 (Mt CH4/yr) of the nine scenarios; index = label, columns = years."""
    z = zipfile.ZipFile(W.SSP_ZIP)
    f = io.TextIOWrapper(z.open("SSP_CMIP6_201811.csv"), encoding="utf-8")
    r = csv.reader(f)
    head = next(r)
    years = [int(y) for y in head[5:]]
    rows = {}
    for x in r:
        if x[2] == W.SSP_REGION and x[3] == W.SSP_VARIABLE and x[1] in W.SSP_SCENARIOS:
            model, label = W.SSP_SCENARIOS[x[1]]
            assert x[0] == model, (x[0], model)
            assert x[4] == "Mt CH4/yr"
            rows[label] = [float(v) for v in x[5:]]
    assert len(rows) == len(W.SSP_SCENARIOS)
    return pd.DataFrame.from_dict(rows, orient="index", columns=years).loc[W.SSP_LABELS]


def ssp_ratios() -> pd.DataFrame:
    """value(year) / value(2050) for 2050..2100 (decadal), per scenario."""
    t = ssp_table()
    cols = [y for y in t.columns if W.PROJ_LAST_YEAR <= y <= W.SSP_LAST_YEAR]
    return t[cols].div(t[W.PROJ_LAST_YEAR], axis=0)


def to_mass(species: str, kt: float) -> float:
    """kg per year from kt CO2-e (AR5 GWP100 of the inventory, item 15)."""
    gas = {"CH4": "CH4", "CH4_fossil": "CH4", "N2O": "N2O", "CO2": None}[species]
    return float(kt) * KT / (W.AR5_GWP100_MASS[gas] if gas else 1.0)


def nodes(sector: str, ssp: Optional[str]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """species -> (t, kg/yr) nodes of the piecewise-linear pathway.

    ssp: SSP label for agricultural CH4 after 2050; None holds every gas at its
    2050 value (only for energy, which has no SSP trend, or as an explicit control).
    """
    proj = sector_projection(sector)
    out = {}
    for species, series in proj.items():
        yrs = np.arange(W.BASE_YEAR, W.PROJ_LAST_YEAR + 1)
        t = list(yrs - W.BASE_YEAR)
        rate = [to_mass(species, series[y]) for y in yrs]
        if sector == "agriculture" and species == "CH4" and ssp is not None:
            ratio = ssp_ratios().loc[ssp]
            for y in ratio.index:
                if y > W.PROJ_LAST_YEAR:
                    t.append(y - W.BASE_YEAR)
                    rate.append(rate[len(yrs) - 1] * float(ratio[y]))
        t.append(W.END_T)
        rate.append(rate[-1])
        out[species] = (np.asarray(t, float), np.asarray(rate, float))
    return out


def pathway(sector: str, ssp: Optional[str] = None) -> EmissionPathway:
    if sector == "agriculture" and ssp is None:
        raise ValueError("agricultural pathways need an SSP label (or use control_pathway)")
    nd = nodes(sector, ssp if sector == "agriculture" else None)
    name = f"NZ {sector}" + (f" [{ssp}]" if sector == "agriculture" else "")
    return EmissionPathway({s: piecewise_linear(t, r) for s, (t, r) in nd.items()}, name)


def control_pathway(sector: str) -> EmissionPathway:
    """Every gas held at its 2050 WEM value to year 200 (old plan control, not used unless chosen)."""
    nd = nodes(sector, None)
    return EmissionPathway({s: piecewise_linear(t, r) for s, (t, r) in nd.items()},
                           f"NZ {sector} [held after 2050]")


def scenarios(sector: str):
    """Scenario labels of a sector: the nine SSPs for agriculture, one for energy."""
    return list(W.SSP_LABELS) if sector == "agriculture" else ["WEM-central"]


def sector_pathway(sector: str, scenario: str) -> EmissionPathway:
    return pathway(sector, scenario if sector == "agriculture" else None)


# ------------------------------------------------------------------ outputs
def _inventory_check():
    """Inventory 2026 against the projection's historical part (item 3)."""
    inv = inventory_table()
    rows = []
    for sector, cat in W.INVENTORY_CATEGORY.items():
        proj = sector_projection(sector)
        for species, ps in proj.items():
            sheet = {"CH4": "CH4", "CH4_fossil": "CH4", "N2O": "N2O", "CO2": "CO2"}[species]
            iv = inv[(cat, sheet)]
            for y in iv.index:
                if y in ps.index:
                    rows.append(dict(sector=sector, species=species, year=int(y), inventory_kt=iv[y],
                                     projection_kt=ps[y], rel_diff=iv[y] / ps[y] - 1.0))
    return pd.DataFrame(rows)


def main() -> int:
    W.OUT.mkdir(exist_ok=True)
    # nodes of every pathway
    rows = []
    for sector in W.SECTORS:
        for sc in scenarios(sector):
            for species, (t, r) in nodes(sector, sc if sector == "agriculture" else None).items():
                for ti, ri in zip(t, r):
                    rows.append(dict(sector=sector, scenario=sc, species=species, t_yr=ti,
                                     year=W.BASE_YEAR + ti, rate_kg_per_yr=ri))
    pd.DataFrame(rows).to_csv(W.OUT / "pathway_nodes.csv", index=False)
    rat = ssp_ratios()
    rat.to_csv(W.OUT / "ssp_ratios.csv", index_label="scenario")

    chk = _inventory_check()
    chk.to_csv(W.OUT / "inventory_check.csv", index=False)
    inv = inventory_table()
    summary = {"projection": W.PROJECTION, "base_year": W.BASE_YEAR}
    rng = {}
    for (sector, species), g in chk.groupby(["sector", "species"]):
        sel = g[g.year.isin([1990, 2017, 2023, 2024])]
        rng[f"{sector}/{species}"] = {
            "rel_diff_1990_2024_min": float(g.rel_diff.min()), "rel_diff_1990_2024_max": float(g.rel_diff.max()),
            "rel_diff_at": {int(y): float(v) for y, v in zip(sel.year, sel.rel_diff)}}
    summary["inventory_minus_projection"] = rng
    ag = inv[("3. Agriculture", "CH4")]
    summary["field_burning_share_of_ag_CH4_2024"] = float(inv[("3.F", "CH4")][2024] / ag[2024])
    summary["projection_kt"] = {s: {sp: {y: float(v[y]) for y in (2024, 2025, 2050)}
                                    for sp, v in sector_projection(s).items()} for s in W.SECTORS}
    summary["energy_CH4_2050_kt"] = float(sector_projection("energy")["CH4_fossil"][2050])
    summary["ssp_ratio_2100_over_2050"] = {k: float(v) for k, v in rat[W.SSP_LAST_YEAR].items()}
    summary["ssp_ag_ch4_all_positive"] = bool((ssp_table() > 0).all().all())
    W.write_json(W.OUT / "data_check.json", summary)
    for k, v in rng.items():
        print(f"  {k:24s} inventory/projection - 1 at 1990/2017/2023/2024: "
              + ", ".join(f"{y}:{d:+.2%}" for y, d in v["rel_diff_at"].items()))
    print(f"  field burning share of ag CH4 2024: {summary['field_burning_share_of_ag_CH4_2024']:.3%}")
    print(f"  energy CH4 2050: {summary['energy_CH4_2050_kt']:.1f} kt CO2-e")
    print("  SSP 2100/2050: " + ", ".join(f"{k} {v:.2f}" for k, v in summary["ssp_ratio_2100_over_2050"].items()))
    print("nz_data done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
