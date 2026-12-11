"""Shared set-up of WP4 (New Zealand crediting error, Methods).

Every choice below follows the baseline agricultural case or a cited source.
"""
from __future__ import annotations

import json
from pathlib import Path

from rpwork.env import REFDATA

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
FIG = HERE / "figures"
NZ_RAW = REFDATA / "NZ" / "downloads"
SSP_RAW = REFDATA / "SSP" / "downloads"

PROJECTIONS_XLSX = NZ_RAW / "Emissions-Projections-Dataset-January-2026.xlsx"
INVENTORY_XLSX = NZ_RAW / "GHG-Inventory-2026-Time-series-emissions-data-1990-to-2024.xlsx"
SSP_ZIP = SSP_RAW / "SSP_CMIP6_201811.csv.zip"

#: t = 0 is 2025; history 1990-2024 is not compensated.
BASE_YEAR = 2025
#: pathway held constant to year 200 after its last data point (as in the baseline case)
END_T = 200.0
PROJECTION = "WEM-central"                       # central projection
PROJ_LAST_YEAR = 2050
SSP_LAST_YEAR = 2100

#: Portfolio horizons, as WP5 (item 14)
HORIZONS = (20.0, 30.0, 50.0, 75.0, 100.0, 120.0, 150.0)
#: k is defined at CT, 100 yr (item 11a)
K_METRIC, K_HORIZON = "CT", 100.0

#: kt CO2-e -> mass with the AR5 GWP100 of the inventory (item 15)
AR5_GWP100_MASS = {"CH4": 28.0, "N2O": 265.0}

#: Sectors (item 16): projection sector codes, gases and the model species.
#: Agricultural CH4 is non-fossil ("CH4"); all energy CH4 is fossil ("CH4_fossil").
SECTORS = {
    "agriculture": {"codes": ("AGRICULTURE",),
                    "gases": {"gases-ch4": "CH4", "gases-n2o": "N2O"}},
    "energy": {"codes": ("NON_TRANSPORT_ENERGY", "TRANSPORT"),
               "gases": {"gases-co2": "CO2", "gases-ch4": "CH4_fossil"}},
}
#: inventory category of each sector (time-series workbook, sheets CO2/CH4/N2O)
INVENTORY_CATEGORY = {"agriculture": "3. Agriculture", "energy": "1. Energy"}

#: The nine CMIP6 core SSP-RCP scenarios of Lund et al. (2020), Gidden et al. (2019)
#: harmonised, as named in SSP_CMIP6_201811.csv (item 5); label used in outputs.
SSP_SCENARIOS = {
    "SSP1-19": ("IMAGE", "SSP1-1.9"),
    "SSP1-26": ("IMAGE", "SSP1-2.6"),
    "SSP2-45": ("MESSAGE-GLOBIOM", "SSP2-4.5"),
    "SSP3-70 (Baseline)": ("AIM/CGE", "SSP3-7.0"),
    "SSP3-LowNTCF": ("AIM/CGE", "SSP3-LowNTCF"),
    "SSP4-34": ("GCAM4", "SSP4-3.4"),
    "SSP4-60": ("GCAM4", "SSP4-6.0"),
    "SSP5-34-OS": ("REMIND-MAGPIE", "SSP5-3.4-OS"),
    "SSP5-85 (Baseline)": ("REMIND-MAGPIE", "SSP5-8.5"),
}
SSP_LABELS = [v[1] for v in SSP_SCENARIOS.values()]
SSP_REGION = "R5.2OECD"                            # item 6
SSP_VARIABLE = "CMIP6 Emissions|CH4|Agriculture"   # item 7: the only gas with an SSP trend

#: Methane conventions: non-fossil is the main case, gas-only the sensitivity case.
CH4_CASES = ("non_fossil", "gas_only")

#: Measure sets: agriculture as baseline Scenario A, energy as Scenario B (adds DACCS)
MEASURE_SET = {"agriculture": "agriculture", "energy": "net_zero"}

K_FILE = OUT / "caps_k.json"
#: Written by hand once k and the caps are fixed.
K_CONFIRMED = HERE / "caps_k_confirmed.json"


def measure_list(sector: str):
    """Baseline measures (methane removal on CH4_gas), caps and costs unscaled."""
    from rpwork import models as M
    return M.agriculture_measures() if MEASURE_SET[sector] == "agriculture" else M.net_zero_measures()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
