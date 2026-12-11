"""The AR6 Table 7.SM.7 gas set (stage wp02).

Inputs (reference_data/IPCC_Ch7, pinned commit, hashes in MANIFEST.json):
  hodnebrog20.csv                lifetime, RE (W m-2 ppb-1) and molar mass of the
                                 halogenated species, the input of the official
                                 notebook 335_chapter7_generate_metrics.ipynb;
  metrics_supplement.csv         notebook output, absolute metrics to 6 figures;
  metrics_supplement_cleaned.csv Table 7.SM.7 as published (3 figures).
The three files list the 246 species with a lifetime in the same order (checked
on load; the cleaned table carries two CAS typos, so rows are matched by order
and lifetime, not by CAS).

Conversion as in the official halogen_generic.py:
  re_per_kg = RE * (1 + ra) / (1e-9 * M / M_AIR * M_ATMOS),
  ra = 0.12 for CFC-11 and CFC-12 (AR6 7.3.2.4), 0 otherwise,
with M_ATMOS = 5.1352e18 kg and M_AIR = 28.97 g/mol (official constants.py).

CO2, CH4 (non-fossil, fossil, gas only) and N2O come from rpwork.climate, which
was validated in WP1. Gas keys: acronym if present, else formula; the two
hexenol isomers that share a formula are told apart by their (e)/(z) prefix.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from cipo.climate import M_AIR, M_ATMOS, Species

from .climate import AR6M, AR6Model
from .env import REFDATA

CH7 = REFDATA / "IPCC_Ch7"
CFC_ADJUSTMENT = {"CFC-11": 0.12, "CFC-12": 0.12}

#: Category header rows of hodnebrog20.csv (one data row, trans-crotonaldehyde,
#: has no CAS and no molar mass either, so headers are listed explicitly).
CATEGORIES = (
    "Chlorofluorocarbons", "Hydrochlorofluorocarbons", "Hydrofluorocarbons",
    "Chlorocarbons and Hydrochlorocarbons", "Bromocarbons: Hydrobromocarbons and Halons",
    "Fully Fluorinated Species", "Halogenated Alcohols and Ethers", "Hydrocarbons",
    "Alcohols: ethers and other oxygenated hydrocarbons", "Iodocarbons and hydroiodocarbons",
    "Nitriles: amines and other nitrogenated hydrocarbons", "Sulfur containing compounds",
    "Silicon containing compounds", "Other compounds",
)

#: Gases taken from rpwork.climate: key -> (name, category, Table 7.SM.7 row index).
CORE = {
    "CO2": ("Carbon dioxide", "Carbon dioxide", 0),
    "CH4": ("Methane, non-fossil (AR6 Table 7.15)", "Methane", None),
    "CH4_fossil": ("Methane, fossil (AR6 Table 7.15)", "Methane", None),
    "CH4_gas": ("Methane, gas only (AR6 Table 7.SM.7)", "Methane", 1),
    "N2O": ("Nitrous oxide", "Nitrous oxide", 2),
}

METRIC_COLS = ("AGWP20", "AGWP100", "AGWP500", "AGTP50", "AGTP100")


def _num(x) -> Optional[float]:
    try:
        return float(str(x).replace("×", "e"))
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class Gas:
    key: str
    name: str
    category: str
    lifetime: Optional[float]          # yr; None for CO2
    re_ppb: Optional[float] = None     # W m-2 ppb-1 incl. adjustment (halogens)
    molar_mass: Optional[float] = None  # g/mol (halogens)
    adjustment: float = 0.0
    cas: str = ""
    formula: str = ""
    acronym: str = ""
    #: absolute metrics of the official notebook output (metrics_supplement.csv)
    official: Dict[str, float] = field(default_factory=dict)
    #: published Table 7.SM.7 values (rounded), absolute and relative
    published: Dict[str, float] = field(default_factory=dict)

    @property
    def re_per_kg(self) -> float:
        return self.re_ppb / (1e-9 * self.molar_mass / M_AIR * M_ATMOS)

    @property
    def is_halogen(self) -> bool:
        return self.key not in CORE


def _read_supplement(path: Path) -> List[List[str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [[c.strip() for c in ln.split(",")] for ln in lines[1:] if ln.strip()]


def _supplement_metrics(row: List[str]) -> Dict[str, float]:
    # columns: Name,CAS,Acronym,Formula,Lifetime,RE,AGWP20,GWP20,AGWP100,GWP100,
    #          AGWP500,GWP500,AGTP50,GTP50,AGTP100,GTP100,CGTP50,CGTP100
    idx = {"AGWP20": 6, "AGWP100": 8, "AGWP500": 10, "AGTP50": 12, "AGTP100": 14}
    return {k: float(row[i]) for k, i in idx.items()}


def _published(row: Dict[str, str]) -> Dict[str, float]:
    out = {}
    for col, key in (("AGWP20 (W m-2 yr kg-1)", "AGWP20"), ("AGWP100 (W m-2 yr kg-1)", "AGWP100"),
                     ("AGWP500 (W m-2 yr kg-1)", "AGWP500"), ("AGTP50 (K kg-1)", "AGTP50"),
                     ("AGTP100 (K kg-1)", "AGTP100"), ("GWP20", "GWP20"), ("GWP100", "GWP100"),
                     ("GWP500", "GWP500"), ("GTP50", "GTP50"), ("GTP100", "GTP100")):
        v = _num(row.get(col))
        if v is not None:
            out[key] = v
    return out


def load_gases(ch7: Path = CH7) -> List[Gas]:
    """CO2, the three methane variants, N2O and the 246 halogenated species."""
    hb_rows, cat = [], None
    with (ch7 / "hodnebrog20.csv").open(encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh):
            name = r["Name"].strip()
            if name in CATEGORIES:
                cat = name
                continue
            if _num(r["Lifetime (yr)"]) is not None:
                hb_rows.append((cat, r))
    sup = _read_supplement(ch7 / "metrics_supplement.csv")
    with (ch7 / "metrics_supplement_cleaned.csv").open(encoding="utf-8") as fh:
        pub = list(csv.DictReader(fh))
    if not (len(hb_rows) == len(sup) - 3 == len(pub) - 3):
        raise ValueError(f"row counts differ: {len(hb_rows)}, {len(sup) - 3}, {len(pub) - 3}")

    gases: List[Gas] = []
    for key, (name, category, i) in CORE.items():
        lt = {"CO2": None, "N2O": 109.0}.get(key, 11.8)
        gases.append(Gas(key, name, category, lt,
                         official=_supplement_metrics(sup[i]) if i is not None else {},
                         published=_published(pub[i]) if i is not None else {}))
    base_keys = [h["Acronym"].strip() or h["Formula"].strip() for _, h in hb_rows]
    for (category, h), s, p in zip(hb_rows, sup[3:], pub[3:]):
        lt = float(h["Lifetime (yr)"])
        for other in (float(s[4]), float(p["Lifetime (yr)"])):
            if abs(other - lt) > max(5e-4, 1e-2 * lt):   # printed to 3 decimals / 2-3 figures
                raise ValueError(f"row order broken at {h['Name']}: {lt} vs {other}")
        acr, formula, name = h["Acronym"].strip(), h["Formula"].strip(), h["Name"].strip()
        key = acr or formula
        if base_keys.count(key) > 1:          # (e)/(z) isomers with one formula
            key = f"{name.split('-')[0].lower()}-{formula}"
        ra = CFC_ADJUSTMENT.get(acr, 0.0)
        gases.append(Gas(key, name, category or "", lt, float(h["RE (W m-2 ppb-1)"]) * (1 + ra),
                         float(h["Molar mass"]) * 1e3, ra, h["CASRN"].strip(), formula, acr,
                         _supplement_metrics(s), _published(p)))
    keys = [g.key for g in gases]
    if len(set(keys)) != len(keys):
        raise ValueError("gas keys are not unique")
    return gases


def atlas_model(gases: Optional[List[Gas]] = None, base: Optional[AR6Model] = None) -> AR6Model:
    """AR6M (non-fossil convention) with every halogenated species added."""
    base = base or AR6M()
    species = dict(base.species)
    for g in gases or load_gases():
        if g.is_halogen:
            species[g.key] = Species(g.key, g.re_per_kg, g.lifetime, 0.0, g.acronym or g.name,
                                     "Hodnebrog et al. (2020); IPCC AR6 Table 7.SM.7")
    return base.replace(species=species)
