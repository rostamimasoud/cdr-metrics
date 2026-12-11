"""Metric translation layer (Methods, decomposition of the compensation ratio; stage wp03).

Notation of the Methods:
  Psi_m(TH)        metric-m effect of a 1 kg CO2 pulse: AGWP, AGTP or iAGTP of CO2
  b_{i,m}(TH)      metric-m cooling of one unit of measure i deployed at t = 0
  D_{i,m}(TH)      = Psi_m / b_{i,m}, storage factor (Definition 2 for m = CT)
  iGTP_s(TH)       gas factor (Theorem 1)
  alpha^{(i,s)}    = iAGTP_s / b_{i,CT}, compensation ratio (Definition 1)
  alpha_M          = M_s D_{i,CT}, conventional ratio, M in {GWP, GTP} (Definition 3)
  eps^M_s          = M_s / iGTP_s - 1, translation error (Corollary 1)
  alpha_m          = M_s D_{i,m}, metric m applied to gas and store (Remark), where
                     the gas metric of m is GWP for CRF, GTP for dT, iGTP for CT.

Everything is closed form within the poly-exponential class.
D_{i,m} is undefined (NaN) where b_{i,m} <= 0, i.e. the store has turned to net
warming under metric m before TH (not attainable). Just above that
point D_{i,dT} is finite but grows without bound (Supplementary Note 4); the values are exact,
not round-off (WP3 validation.py, crossover_smoothness), and are returned as they
are. No masking is applied here or in WP3 (by design); a caller
that needs to know how close a store is to the crossover under parameter
uncertainty should use the share of undefined draws (WP3 dT_share.py).
All functions accept a scalar or an array of horizons.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict

import numpy as np
from cipo.profiles import Intervention

from .metrics import METRICS, rf_signal, temperature_signal

#: Gas metric induced by each portfolio metric when it is applied to a gas pulse.
GAS_METRIC = {"CRF": "GWP", "dT": "GTP", "CT": "iGTP"}
GAS_METRICS = ("iGTP", "GWP", "GTP")
#: Portfolio metric whose CO2 effect normalises each gas metric.
STORE_METRIC = {v: k for k, v in GAS_METRIC.items()}


def _h(horizon) -> np.ndarray:
    return np.asarray(horizon, dtype=float)


def _out(x, horizon):
    return float(x) if np.ndim(horizon) == 0 else x


def co2_effect(cm, metric: str, horizon) -> np.ndarray:
    """Psi_m(TH): AGWP, AGTP or iAGTP of a 1 kg CO2 pulse."""
    h = _h(horizon)
    return {"CRF": cm.agwp, "dT": cm.agtp, "CT": cm.iagtp}[metric]("CO2", h)


def gas_factor(cm, gas: str, horizon, metric: str = "iGTP"):
    """iGTP_s, GWP_s or GTP_s at TH."""
    h = _h(horizon)
    f = {"iGTP": cm.igtp, "GWP": cm.gwp, "GTP": cm.gtp}[metric]
    return _out(f(gas, h), horizon)


def credits(cm, iv: Intervention, horizon) -> Dict[str, np.ndarray]:
    """b_{i,m}(TH) for m = CRF, dT, CT, one unit deployed at t = 0 (positive = cooling)."""
    h = _h(horizon)
    rf, temp = rf_signal(cm, iv), temperature_signal(cm, iv)
    return {"CRF": -rf.definite(h), "dT": -temp.eval(h), "CT": -temp.definite(h)}


def storage_factor(cm, iv: Intervention, horizon, metric: str = "CT"):
    """D_{i,m}(TH) = Psi_m / b_{i,m}; NaN where b_{i,m} <= 0."""
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    b = credits(cm, iv, horizon)[metric]
    psi = co2_effect(cm, metric, horizon)
    d = np.where(b > 0, psi / np.where(b > 0, b, 1.0), np.nan)
    return _out(d, horizon)


def compensation_ratio(cm, iv: Intervention, gas: str, horizon):
    """alpha^{(i,s)}(TH) = iAGTP_s / b_i, Definition 1 (computed directly, not factorised)."""
    h = _h(horizon)
    b = credits(cm, iv, h)["CT"]
    a = np.where(b > 0, cm.iagtp(gas, h) / np.where(b > 0, b, 1.0), np.nan)
    return _out(a, horizon)


def conventional_ratio(cm, iv: Intervention, gas: str, horizon, metric: str = "GWP"):
    """alpha_M = M_s * D_{i,CT}, Definition 3 (M = GWP or GTP; iGTP gives Theorem 1)."""
    return gas_factor(cm, gas, horizon, metric) * storage_factor(cm, iv, horizon, "CT")


def translation_error(cm, gas: str, horizon, metric: str = "GWP"):
    """eps^M_s = M_s / iGTP_s - 1, Corollary 1."""
    return gas_factor(cm, gas, horizon, metric) / gas_factor(cm, gas, horizon, "iGTP") - 1.0


@dataclass(frozen=True)
class Translation:
    gas: str
    measure: str
    horizon: float
    metric: str               # GWP, GTP (Definition 3) or CRF, dT, CT (Remark)
    compensation_ratio: float  # alpha^{(i,s)}, Definition 1
    translated: float          # gas_factor * storage_factor
    gas_factor: float          # M_s
    storage_factor: float      # D_{i,CT} for GWP/GTP, D_{i,m} for CRF/dT/CT
    igtp: float                # exact gas factor
    d_ct: float                # exact storage factor
    gas_error: float           # M_s / iGTP_s - 1
    storage_error: float       # storage_factor / D_{i,CT} - 1 (0 for GWP, GTP, CT)
    total_error: float         # translated / compensation_ratio - 1

    def as_dict(self) -> dict:
        return asdict(self)


def translate(cm, gas: str, iv: Intervention, horizon: float, metric: str = "GWP") -> Translation:
    """Compensation ratio, its metric equivalent, and the two factors.

    metric "GWP" or "GTP": conventional gas metric, cumulative-temperature store
    (Definition 3, error = Corollary 1). metric "CRF" or "dT": the metric is
    applied to gas and store (Remark); the gas factor is GWP or GTP and the
    storage factor D_{i,m}. metric "CT" returns the exact factorisation.
    """
    h = float(horizon)
    if metric in ("GWP", "GTP"):
        gm, sm = metric, "CT"
    elif metric in METRICS:
        gm, sm = GAS_METRIC[metric], metric
    else:
        raise ValueError("metric must be GWP, GTP, CRF, dT or CT")
    g = gas_factor(cm, gas, h, gm)
    d = storage_factor(cm, iv, h, sm)
    ig = gas_factor(cm, gas, h, "iGTP")
    dct = storage_factor(cm, iv, h, "CT")
    alpha = compensation_ratio(cm, iv, gas, h)
    return Translation(gas, iv.display, h, metric, alpha, g * d, g, d, ig, dct,
                       g / ig - 1.0, d / dct - 1.0, g * d / alpha - 1.0)
