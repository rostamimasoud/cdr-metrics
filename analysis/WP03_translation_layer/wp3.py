"""Shared set-up of WP3: the WP2 grid, measures and draws (imported read-only from WP02)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from cipo.profiles import PermanentRemoval, SpeciesRemoval
from rpwork.env import wp_dir

sys.path.insert(0, str(wp_dir(2)))
import atlas as A2      # noqa: E402  WP02_multigas_atlas/atlas.py
import params as P2     # noqa: E402  WP02_multigas_atlas/params.py

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
FIG = HERE / "figures"
TH, TH_FINE, TAU_BAR, FAMILIES = A2.TH, A2.TH_FINE, A2.TAU_BAR, A2.FAMILIES
REMOVED = A2.REMOVED                    # CH4_gas only (no N2O removal, see WP02 atlas.py)
METRICS = ("CRF", "dT", "CT")
#: (portfolio metric applied to the store, gas metric it induces), storage-by-metric remark
PAIRS = (("CRF", "GWP"), ("dT", "GTP"))


def cells():
    """(family, tau_bar) of WP2 followed by the two species removals (tau_bar NaN)."""
    return A2.cells() + [(f"Species removal ({s})", np.nan) for s in REMOVED]


def measure(family: str, tau_bar: float, durability: float = 1.0):
    """The measure of a cell, or None when afforestation cannot reach tau_bar."""
    if family == "Permanent removal":
        return PermanentRemoval()
    if family.startswith("Species removal"):
        return SpeciesRemoval(species=family[family.index("(") + 1:-1])
    iv = A2.measure(family, tau_bar * durability)
    if np.isnan(getattr(iv, "tau_disturbance", 0.0)):
        return None
    return iv
