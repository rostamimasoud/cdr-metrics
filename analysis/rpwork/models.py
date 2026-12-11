"""Case studies on top of the upstream scenario definitions (read-only).

The agricultural pathway, measures, unit costs and capacities are those of
WP1/upstream/scripts/scenarios.py. Direct methane removal is switched to the
gas-only methane response ("CH4_gas"): the removed molecule is atmospheric
methane, so neither the fossil oxidation CO2 nor the non-fossil feed-carbon
uptake of an emission belongs to it.
"""

from __future__ import annotations

import dataclasses
from typing import List, NamedTuple, Optional, Sequence

import scenarios as _sc  # WP1/upstream/scripts/scenarios.py
from cipo import EmissionPathway, PowerCost
from cipo.profiles import SpeciesRemoval

from .climate import AR6M, AR6Model

GT, MT = _sc.GT, _sc.MT
UNIT_COSTS = dict(_sc.UNIT_COSTS)
CAPS = dict(_sc.CAPS_AGRICULTURE)

#: Upstream builders, kept before any patching by run_d1b.
_UPSTREAM_AGRICULTURE = _sc.agriculture_measures
_UPSTREAM_NET_ZERO = _sc.net_zero_measures


def gas_only_removal(measures: Sequence) -> List:
    """Copy of a measure list with methane removal acting on CH4_gas."""
    out = []
    for m in measures:
        if isinstance(m, SpeciesRemoval) and m.species in ("CH4", "CH4_fossil"):
            m = dataclasses.replace(m, species="CH4_gas")
        out.append(m)
    return out


def agriculture_measures(convex: bool = True) -> List:
    return gas_only_removal(_UPSTREAM_AGRICULTURE(convex))


def net_zero_measures(convex: bool = True) -> List:
    return gas_only_removal(_UPSTREAM_NET_ZERO(convex))


def with_cost_curvature(measures: Sequence, gamma: float) -> List:
    """Same measures with power-cost exponent gamma (reference scale = half cap)."""
    out = []
    for m in measures:
        cm = m.cost_model
        if not isinstance(cm, PowerCost):
            raise TypeError(f"{m.name}: expected PowerCost, got {type(cm).__name__}")
        out.append(dataclasses.replace(m, cost_model=PowerCost(cm.unit_cost, float(gamma), cm.reference_scale)))
    return out


def without_caps(measures: Sequence) -> List:
    return [dataclasses.replace(m, max_scale=None) for m in measures]


def with_caps_scaled(measures: Sequence, k: float) -> List:
    """Every cap multiplied by k, keeping the upstream rule that the power-cost
    reference scale is half the cap (scenarios._cost), so it scales with k too."""
    out = []
    for m in measures:
        cm = m.cost_model
        if m.max_scale is None:
            raise ValueError(f"{m.name}: no cap to scale")
        if isinstance(cm, PowerCost):
            if abs(cm.reference_scale - 0.5 * m.max_scale) > 1e-9 * m.max_scale:
                raise ValueError(f"{m.name}: reference scale is not half the cap")
            cm = PowerCost(cm.unit_cost, cm.gamma, cm.reference_scale * k)
        out.append(dataclasses.replace(m, max_scale=m.max_scale * k, cost_model=cm))
    return out


class Case(NamedTuple):
    model: AR6Model
    pathway: EmissionPathway
    measures: List


def agriculture_case(ch4: str = "non_fossil", convex: bool = True,
                     model: Optional[AR6Model] = None) -> Case:
    """Agricultural pathway of the reference implementation (CH4 + N2O)."""
    return Case(model or AR6M(ch4=ch4), _sc.agriculture_pathway(), agriculture_measures(convex))


def species_pathway(pathway: EmissionPathway, species: Sequence[str]) -> EmissionPathway:
    """Sub-pathway with the selected species only."""
    return EmissionPathway({s: pathway.emissions[s] for s in species},
                           f"{pathway.name} [{'+'.join(species)}]")
