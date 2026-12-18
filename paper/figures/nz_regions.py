"""Agricultural greenhouse-gas emissions of the New Zealand regions per unit area (Fig. 11a).

Boundaries: Natural Earth 1:10m admin-1 regions (public domain), map_data/nz_regions_10m.json.
Emissions: Stats NZ, Greenhouse gas emissions by region (industry and household), year ended
2024 (CC BY 4.0): emissions of the agriculture, forestry and fishing industry (ANZSIC06 A) of
each region, in kt CO2-e as published. Stats NZ reports Tasman and Nelson together for this
industry, so the two regions share one value. Areas are computed from the boundary polygons in a
Lambert azimuthal equal-area projection centred on New Zealand.

The regional total methane in the same table is not mapped: it includes landfill and other urban
sources, which would show Auckland and Nelson as methane hot spots, whereas 91 % of national
methane is agricultural.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BOUNDARIES = HERE / "map_data" / "nz_regions_10m.json"
EMISSIONS = (HERE.parent.parent / "analysis" / "reference_data" / "NZ" / "regional_emissions"
             / "greenhouse-gas-emissions-by-region-industry-and-household-year-ended-2024.csv")
YEAR = "2024"
#: Natural Earth region name -> Stats NZ region name
NAME = {"Northland": "Northland", "Auckland": "Auckland", "Waikato": "Waikato",
        "Bay of Plenty": "Bay of Plenty", "Gisborne District": "Gisborne", "Hawke's Bay": "Hawke's Bay",
        "Taranaki": "Taranaki", "Manawatu-Wanganui": "Manawatu-Whanganui", "Wellington": "Wellington",
        "Tasman District": "Tasman", "Nelson City": "Nelson", "Marlborough District": "Marlborough",
        "West Coast": "West Coast", "Canterbury": "Canterbury", "Otago": "Otago", "Southland": "Southland"}
LAT0, LON0 = np.radians(-41.0), np.radians(173.0)
R_EARTH = 6371.0088  # km, mean radius


def _laea(lon, lat):
    """Lambert azimuthal equal-area projection (km) about (LON0, LAT0)."""
    lam, phi = np.radians(lon), np.radians(lat)
    k = np.sqrt(2.0 / (1.0 + np.sin(LAT0) * np.sin(phi) + np.cos(LAT0) * np.cos(phi) * np.cos(lam - LON0)))
    x = R_EARTH * k * np.cos(phi) * np.sin(lam - LON0)
    y = R_EARTH * k * (np.cos(LAT0) * np.sin(phi) - np.sin(LAT0) * np.cos(phi) * np.cos(lam - LON0))
    return x, y


def _ring_area(ring):
    lon = np.where(ring[:, 0] < 0, ring[:, 0] + 360.0, ring[:, 0])
    x, y = _laea(lon, ring[:, 1])
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def polygons(geom):
    """List of polygons, each a list of rings (outer first) as [n x 2] arrays."""
    if geom["type"] == "Polygon":
        return [[np.asarray(r, float) for r in geom["coordinates"]]]
    return [[np.asarray(r, float) for r in p] for p in geom["coordinates"]]


def area_km2(geom):
    return sum(_ring_area(p[0]) - sum(_ring_area(h) for h in p[1:]) for p in polygons(geom))


INDUSTRY = "Agriculture, forestry, and fishing"
JOINT = {"Tasman": "Tasman/Nelson", "Nelson": "Tasman/Nelson"}  # reported together for INDUSTRY


def regional_emissions():
    """Stats NZ region -> emissions of INDUSTRY in YEAR (kt CO2-e)."""
    out = {}
    with open(EMISSIONS, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if (r["Year"] == YEAR and r["Anzsic_descriptor"] == INDUSTRY
                    and r["Gas"] == "Carbon dioxide equivalents"
                    and r["Sub_industry"] == "Total" and r["Household_category"] == "Total"):
                out[r["Region"]] = float(r["Data_value"])
    return out


def regions():
    """The 16 regions with area (km2), emissions (kt CO2-e) and intensity (t CO2-e km-2).

    Tasman and Nelson carry the intensity of their joint total over their joint area.
    """
    feats = json.loads(BOUNDARIES.read_text(encoding="utf-8"))["features"]
    emis = regional_emissions()
    rows = [{"name": NAME[f["properties"]["name"]], "geometry": f["geometry"],
             "area_km2": area_km2(f["geometry"])}
            for f in feats if f["properties"]["name"] in NAME]
    assert len(rows) == 16, len(rows)
    joint_area = sum(r["area_km2"] for r in rows if r["name"] in JOINT)
    for r in rows:
        if r["name"] in JOINT:
            e, a = emis[JOINT[r["name"]]], joint_area
        else:
            e, a = emis[r["name"]], r["area_km2"]
        r["emissions_kt_co2e"] = e
        r["intensity_t_per_km2"] = 1e3 * e / a
    return rows


def other_land():
    """Outlying islands inside the boundary file that are not one of the 16 regions."""
    feats = json.loads(BOUNDARIES.read_text(encoding="utf-8"))["features"]
    return [f["geometry"] for f in feats if f["properties"]["name"] not in NAME]


if __name__ == "__main__":
    rows = sorted(regions(), key=lambda r: -r["intensity_t_per_km2"])
    emis = regional_emissions()
    tot_e = sum(v for k, v in emis.items() if k not in ("Tasman", "Nelson"))
    tot_a = sum(r["area_km2"] for r in rows)
    print(f"{'region':22s} {'area km2':>10s} {'kt CO2e':>9s} {'t CO2e/km2':>11s}")
    for r in rows:
        print(f"{r['name']:22s} {r['area_km2']:10.0f} {r['emissions_kt_co2e']:9.1f} {r['intensity_t_per_km2']:11.1f}")
    print(f"{'national':22s} {tot_a:10.0f} {tot_e:9.1f} {1e3 * tot_e / tot_a:11.1f}")
