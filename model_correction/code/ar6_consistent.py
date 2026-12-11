"""AR6-consistent variant of the cipo climate model (original source untouched).

The pinned upstream model (WP1/upstream, commit 7c8f36e) departs from the
official IPCC AR6 WGI Chapter 7 metric calculation in three places. This module
builds a subclass that follows the official code
(github.com/IPCC-WG1/Chapter-7, src/ar6/metrics, notebook 335) and leaves every
other ingredient of the upstream model as it is.

1. Climate-carbon feedback on CO2 itself.
   AR6 7.6.1.3: the feedback "is already included in the carbon cycle models
   that are used to generate the radiative effects of a pulse of CO2 (Joos et
   al., 2013)". The official co2_analytical() therefore adds no feedback to
   CO2; carbon_cycle_adjustment() (Gasser et al. 2017) is applied to non-CO2
   species only, driven by their own AGTP. Upstream adds it to CO2 as well,
   which raises AGWP_CO2(100) from 8.95e-14 to 9.41e-14 W m-2 yr kg-1.
   The same applies to CO2 released by temporary stores, because their
   response is built from the CO2 kernel.

2. CO2 from methane oxidation (AR6 Eq. 7.SM.5.8 and 7.6.1.3).
   Source flux Y (M_CO2/M_CH4) tau_OH^-1 exp(-t/tau_OH), with Y = 0.75 and
   tau_OH = 9.7 yr, so the CO2 produced totals Y M_CO2/M_CH4 = 2.06 kg per kg
   CH4. The rate 1/tau_OH (not 1/11.8) is the one that reproduces the
   official response file data_input/metrics/ch4_extra_response_functions.csv
   to 4 significant figures. Fossil methane adds this flux. Non-fossil
   methane additionally carries the uptake of its carbon from the atmosphere,
   a CO2 removal of M_CO2/M_CH4 at t = 0, so its net is about -0.69 kg CO2 per
   kg CH4 (the AR6 "sink of 0.7 kg"). Upstream uses Y = 1 at rate 1/tau for
   fossil methane and no carbon term for biogenic methane.

3. Thermal response constants.
   Official values q = (0.443767728883447, 0.313998206372015) K (W m-2)^-1,
   d = (3.424102092311, 285.003477841911) yr. Upstream rounds them
   (0.7578 x (0.5856, 0.4144), (3.424, 285.0)); the effect is below 0.01 %.

Every kernel stays inside the poly-exponential class, so the closed-form
machinery of cipo is reused without change.

Note on the published AR6 numbers. The official carbon-cycle adjustment
(gasser.py) is a 0.1-yr rectangle-rule convolution in which the delta part of
r(t) and the first decay sample both get full weight. Its discrete r(t)
integrates to -0.0029 instead of 0, and the scheme is first order in the step:
AGTP_cc(CH4, 100 yr) is 1.87e-16 at dt = 0.1, 2.58e-16 at dt = 0.01 and
2.655e-16 in closed form. The published methane GTP100 values (4.7 and 7.5)
are therefore about 0.2 lower than the converged value of the same model.
validate_metrics.py reports both comparisons.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from cipo.climate import (
    MOLAR_MASS,
    CarbonClimateFeedback,
    CarbonCycle,
    ClimateModel,
    Species,
    ThermalResponse,
    _default_species,
)
from cipo.expsum import ExpSum

AR6_OFFICIAL_THERMAL = ThermalResponse(
    (0.443767728883447, 0.313998206372015),
    (3.424102092311, 285.003477841911),
    "IPCC AR6 WGI Ch.7 notebook 335 (q, d as used for Table 7.15)",
)

#: Methane oxidation constants, AR6 7.6.1.3 and Eq. 7.SM.5.8.
METHANE_YIELD = 0.75
TAU_OH = 9.7

#: Which methane species carry which carbon accounting.
METHANE_ORIGIN = {"CH4": "non_fossil", "CH4_fossil": "fossil"}


class AR6ConsistentModel(ClimateModel):
    """cipo ClimateModel with the AR6 metric conventions listed above.

    Parameters
    ----------
    methane_yield, tau_oh
        Oxidation yield and OH lifetime of Eq. 7.SM.5.8.
    biogenic_uptake
        Charge non-fossil methane with the atmospheric uptake of its carbon
        (AR6 Table 7.15 convention). Set False when that uptake is already
        booked elsewhere, e.g. in a land-sector inventory.
    """

    def __init__(
        self,
        thermal: ThermalResponse = AR6_OFFICIAL_THERMAL,
        carbon: CarbonCycle = CarbonCycle(),
        species: Optional[Dict[str, Species]] = None,
        feedback: Optional[CarbonClimateFeedback] = CarbonClimateFeedback(),
        forcing_2x: float = 3.93,
        methane_yield: float = METHANE_YIELD,
        tau_oh: float = TAU_OH,
        biogenic_uptake: bool = True,
    ) -> None:
        if species is None:
            species = _default_species()
            # Methane as a gas only (own forcing + carbon-cycle feedback, no
            # carbon by-product). Used for direct methane removal, where the
            # origin of the removed molecule and the fate of its carbon are
            # not those of an emission.
            ch4 = species["CH4"]
            species["CH4_gas"] = Species(
                "CH4_gas", ch4.re_per_kg, ch4.tau, 0.0, "CH$_4$ (gas only)", ch4.source
            )
        # Oxidation CO2 is handled here, not through Species.co2_yield.
        species = {
            k: Species(v.name, v.re_per_kg, v.tau, 0.0, v.label, v.source)
            for k, v in dict(species).items()
        }
        super().__init__(thermal, carbon, species, feedback, forcing_2x)
        self.methane_yield = float(methane_yield)
        self.tau_oh = float(tau_oh)
        self.biogenic_uptake = bool(biogenic_uptake)

    # ----------------------------------------------------------- identity
    def _extra(self) -> dict:
        return dict(
            methane_yield=self.methane_yield,
            tau_oh=self.tau_oh,
            biogenic_uptake=self.biogenic_uptake,
        )

    def signature(self) -> tuple:
        # Pathways cache responses by signature; the tag keeps this model from
        # colliding with an upstream model that has the same base parameters.
        return ("AR6Consistent",) + tuple(sorted(self._extra().items())) + super().signature()

    def replace(self, **kwargs) -> "AR6ConsistentModel":
        base = dict(
            thermal=self.thermal,
            carbon=self.carbon,
            species=self.species,
            feedback=self.feedback,
            forcing_2x=self.forcing_2x,
        )
        base.update(self._extra())
        base.update(kwargs)
        return AR6ConsistentModel(**base)

    def with_perturbation(self, *args, **kwargs) -> "AR6ConsistentModel":
        plain = super().with_perturbation(*args, **kwargs)
        return AR6ConsistentModel(
            plain.thermal,
            plain.carbon,
            plain.species,
            plain.feedback,
            plain.forcing_2x,
            **self._extra(),
        )

    # ------------------------------------------------------------ kernels
    def own_rf_kernel(self, name: str) -> ExpSum:
        """Forcing of the emitted gas itself, without any CO2 by-product."""
        sp = self.species[name]
        return self._cached(
            "rfown:" + name, lambda: self.irf(name).scaled(sp.re_per_kg)
        )

    def oxidation_rf(self, name: str) -> ExpSum:
        """Forcing of the CO2 terms of methane, AR6 Eq. 7.SM.5.8."""

        def build() -> ExpSum:
            origin = METHANE_ORIGIN.get(name)
            if origin is None:
                return ExpSum.zero()
            ratio = MOLAR_MASS["CO2"] / MOLAR_MASS["CH4"]
            co2_rf = self.carbon.irf().scaled(self.species["CO2"].re_per_kg)
            source = ExpSum.exponential(
                self.methane_yield * ratio / self.tau_oh, 1.0 / self.tau_oh
            )
            kern = source.conv(co2_rf)
            if origin == "non_fossil" and self.biogenic_uptake:
                # Carbon taken from the atmosphere at emission: -ratio * delta.
                kern = kern - co2_rf.scaled(ratio)
            return kern

        return self._cached("rfox:" + name, build)

    def rf_kernel_direct(self, name: str) -> ExpSum:
        return self._cached(
            "rf0:" + name,
            lambda: self.own_rf_kernel(name) + self.oxidation_rf(name),
        )

    def feedback_rf(self, name: str) -> ExpSum:
        """Gasser et al. feedback, non-CO2 species only, driven by own AGTP."""

        def build() -> ExpSum:
            if self.feedback is None or self.species[name].tau is None:
                return ExpSum.zero()
            total = ExpSum.zero()
            temperature = self.own_rf_kernel(name).conv(self.thermal.kernel())
            co2_rf = self.carbon.irf().scaled(self.species["CO2"].re_per_kg)
            for _ in range(max(self.feedback.order, 0)):
                extra_rf = self.feedback.apply(temperature).conv(co2_rf)
                total = total + extra_rf
                temperature = extra_rf.conv(self.thermal.kernel())
            return total

        return self._cached("rffb:" + name, build)


def AR6C(feedback: bool = True, **kwargs) -> AR6ConsistentModel:
    """The AR6-consistent default model."""
    return AR6ConsistentModel(
        feedback=CarbonClimateFeedback() if feedback else None, **kwargs
    )


#: Official AR6 values (Table 7.15 and Table 7.SM.7 / metrics_supplement).
AR6_TABLE = {
    ("AGWP", "CO2", 20): 2.43e-14,
    ("AGWP", "CO2", 100): 8.95e-14,
    ("AGWP", "CO2", 500): 3.14e-13,
    ("AGTP", "CO2", 50): 4.28e-16,
    ("AGTP", "CO2", 100): 3.95e-16,
    ("GWP", "CH4", 20): 79.7,
    ("GWP", "CH4_fossil", 20): 82.5,
    ("GWP", "N2O", 20): 273.0,
    ("GWP", "CH4", 100): 27.0,
    ("GWP", "CH4_fossil", 100): 29.8,
    ("GWP", "N2O", 100): 273.0,
    ("GWP", "CH4", 500): 7.2,
    ("GWP", "CH4_fossil", 500): 10.0,
    ("GWP", "N2O", 500): 130.0,
    ("GTP", "CH4", 50): 10.4,
    ("GTP", "CH4_fossil", 50): 13.2,
    ("GTP", "N2O", 50): 290.0,
    ("GTP", "CH4", 100): 4.7,
    ("GTP", "CH4_fossil", 100): 7.5,
    ("GTP", "N2O", 100): 233.0,
}
