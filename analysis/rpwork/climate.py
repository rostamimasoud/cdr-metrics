"""AR6-consistent climate model of the study.

Canonical successor of model_correction/code/ar6_consistent.py (kept there as the
record of the correction step). Differences from the pinned upstream model
(cipo/climate.py), all following the official IPCC AR6 WGI
Chapter 7 metric code (github.com/IPCC-WG1/Chapter-7, src/ar6/metrics):

1. No climate-carbon feedback on CO2 itself: the Joos et al. (2013) impulse
   response already contains it (AR6 7.6.1.3). The Gasser et al. (2017)
   feedback acts on non-CO2 species only, driven by their own AGTP.
2. Methane carbon terms (AR6 Eq. 7.SM.5.8): oxidation CO2 with yield 0.75,
   released at rate 1/tau_OH (tau_OH = 9.7 yr), i.e. 2.06 kg CO2 per kg CH4.
   Fossil methane adds this CO2. Non-fossil methane is also charged with the
   atmospheric uptake of its carbon at emission, net -0.69 kg CO2 per kg.
3. Unrounded thermal-response constants of the AR6 metric code.

Methane conventions (instance attribute ``ch4``):
  "non_fossil"  species "CH4" carries the AR6 Table 7.15 non-fossil carbon
                terms (main case of the study);
  "gas_only"    species "CH4" is the gas only (own forcing + Gasser feedback),
                as in the published compensation-ratio benchmark; sensitivity case.
In both conventions "CH4_gas" is the gas only (used for direct methane
removal) and "CH4_fossil" carries the fossil oxidation CO2.

Methane-family perturbations: a radiative-efficiency or lifetime factor given
for any of CH4, CH4_gas, CH4_fossil is applied to all three, so emitted and
removed methane share a draw; a lifetime factor also scales tau_OH.
"""

from __future__ import annotations

from typing import Dict, Optional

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

__all__ = ["AR6Model", "AR6M", "AR6_OFFICIAL_THERMAL", "AR6_TABLE", "CH4_CONVENTIONS",
           "METHANE_FAMILY", "AR6_AGWP_CO2"]

AR6_OFFICIAL_THERMAL = ThermalResponse(
    (0.443767728883447, 0.313998206372015),
    (3.424102092311, 285.003477841911),
    "IPCC AR6 WGI Ch.7 notebook 335 (q, d as used for Table 7.15)",
)

METHANE_YIELD = 0.75
TAU_OH = 9.7
CH4_CONVENTIONS = ("non_fossil", "gas_only")
METHANE_FAMILY = ("CH4", "CH4_gas", "CH4_fossil")


def _expand_methane(scales: Optional[Dict[str, float]]) -> Optional[Dict[str, float]]:
    if not scales:
        return scales
    out = dict(scales)
    given = [s for s in METHANE_FAMILY if s in out]
    if given:
        factor = out[given[0]]
        for s in METHANE_FAMILY:
            out.setdefault(s, factor)
    return out


class AR6Model(ClimateModel):
    """cipo ClimateModel with AR6 metric conventions and a methane convention."""

    def __init__(
        self,
        thermal: ThermalResponse = AR6_OFFICIAL_THERMAL,
        carbon: CarbonCycle = CarbonCycle(),
        species: Optional[Dict[str, Species]] = None,
        feedback: Optional[CarbonClimateFeedback] = CarbonClimateFeedback(),
        forcing_2x: float = 3.93,
        ch4: str = "non_fossil",
        methane_yield: float = METHANE_YIELD,
        tau_oh: float = TAU_OH,
    ) -> None:
        if ch4 not in CH4_CONVENTIONS:
            raise ValueError(f"ch4 must be one of {CH4_CONVENTIONS}, got {ch4!r}")
        if species is None:
            species = _default_species()
            base = species["CH4"]
            species["CH4_gas"] = Species("CH4_gas", base.re_per_kg, base.tau, 0.0,
                                         "CH$_4$ (gas only)", base.source)
        # Methane carbon is handled in oxidation_rf, not through co2_yield.
        species = {k: Species(v.name, v.re_per_kg, v.tau, 0.0, v.label, v.source)
                   for k, v in dict(species).items()}
        super().__init__(thermal, carbon, species, feedback, forcing_2x)
        self.ch4 = ch4
        self.methane_yield = float(methane_yield)
        self.tau_oh = float(tau_oh)

    # ------------------------------------------------------------ identity
    def _extra(self) -> dict:
        return dict(ch4=self.ch4, methane_yield=self.methane_yield, tau_oh=self.tau_oh)

    def origin(self, name: str) -> Optional[str]:
        """Carbon accounting of a species: 'fossil', 'non_fossil' or None."""
        if name == "CH4_fossil":
            return "fossil"
        if name == "CH4" and self.ch4 == "non_fossil":
            return "non_fossil"
        return None

    def signature(self) -> tuple:
        # Pathway response caches are keyed on this; the tag and the methane
        # convention keep models with equal base parameters apart.
        return ("rpwork.AR6Model",) + tuple(sorted(self._extra().items())) + super().signature()

    def replace(self, **kwargs) -> "AR6Model":
        base = dict(thermal=self.thermal, carbon=self.carbon, species=self.species,
                    feedback=self.feedback, forcing_2x=self.forcing_2x)
        base.update(self._extra())
        base.update(kwargs)
        return AR6Model(**base)

    def with_perturbation(self, thermal_scale: float = 1.0, re_scale=None, tau_scale=None,
                          a0_scale: float = 1.0, gamma_scale: float = 1.0) -> "AR6Model":
        re_scale = _expand_methane(re_scale)
        tau_scale = _expand_methane(tau_scale)
        plain = ClimateModel.with_perturbation(self, thermal_scale, re_scale, tau_scale,
                                               a0_scale, gamma_scale)
        extra = self._extra()
        if tau_scale and "CH4" in tau_scale:
            extra["tau_oh"] = self.tau_oh * float(tau_scale["CH4"])
        return AR6Model(plain.thermal, plain.carbon, plain.species, plain.feedback,
                        plain.forcing_2x, **extra)

    # ------------------------------------------------------------- kernels
    def own_rf_kernel(self, name: str) -> ExpSum:
        """Forcing of the emitted gas itself, without any CO2 by-product."""
        sp = self.species[name]
        return self._cached("rfown:" + name, lambda: self.irf(name).scaled(sp.re_per_kg))

    def oxidation_rf(self, name: str) -> ExpSum:
        """Forcing of the CO2 terms of methane, AR6 Eq. 7.SM.5.8."""

        def build() -> ExpSum:
            origin = self.origin(name)
            if origin is None:
                return ExpSum.zero()
            ratio = MOLAR_MASS["CO2"] / MOLAR_MASS["CH4"]
            co2_rf = self.carbon.irf().scaled(self.species["CO2"].re_per_kg)
            source = ExpSum.exponential(self.methane_yield * ratio / self.tau_oh, 1.0 / self.tau_oh)
            kern = source.conv(co2_rf)
            if origin == "non_fossil":
                kern = kern - co2_rf.scaled(ratio)  # carbon taken up at emission
            return kern

        return self._cached("rfox:" + name, build)

    def rf_kernel_direct(self, name: str) -> ExpSum:
        return self._cached("rf0:" + name,
                            lambda: self.own_rf_kernel(name) + self.oxidation_rf(name))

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


def AR6M(feedback: bool = True, ch4: str = "non_fossil", **kwargs) -> AR6Model:
    """AR6-consistent model; drop-in replacement for cipo.AR6(feedback)."""
    return AR6Model(feedback=CarbonClimateFeedback() if feedback else None, ch4=ch4, **kwargs)


#: AR6 Table 7.SM.7 absolute CO2 metrics (the upstream AR6_REFERENCE holds AR5 values).
AR6_AGWP_CO2 = {20: 2.43e-14, 100: 8.95e-14, 500: 3.14e-13}

#: Published AR6 values (Table 7.15; Table 7.SM.7 for absolute CO2 metrics).
AR6_TABLE = {
    ("AGWP", "CO2", 20): 2.43e-14, ("AGWP", "CO2", 100): 8.95e-14, ("AGWP", "CO2", 500): 3.14e-13,
    ("AGTP", "CO2", 50): 4.28e-16, ("AGTP", "CO2", 100): 3.95e-16,
    ("GWP", "CH4", 20): 79.7, ("GWP", "CH4_fossil", 20): 82.5, ("GWP", "N2O", 20): 273.0,
    ("GWP", "CH4", 100): 27.0, ("GWP", "CH4_fossil", 100): 29.8, ("GWP", "N2O", 100): 273.0,
    ("GWP", "CH4", 500): 7.2, ("GWP", "CH4_fossil", 500): 10.0, ("GWP", "N2O", 500): 130.0,
    ("GTP", "CH4", 50): 10.4, ("GTP", "CH4_fossil", 50): 13.2, ("GTP", "N2O", 50): 290.0,
    ("GTP", "CH4", 100): 4.7, ("GTP", "CH4_fossil", 100): 7.5, ("GTP", "N2O", 100): 233.0,
}
