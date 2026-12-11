"""Pre-execution check for WP5-WP7: is the agricultural case attainable under
all three metrics (CRF, endpoint dT, CT) within capacity?

Per-unit credit b_{i,m}(TH) of a deployment made at t = 0:
  CRF : -integral_0^TH RF_i(t) dt      (RF_i = store flux * CO2 forcing kernel)
  dT  : -AGTP_{F_i}(TH)
  CT  : -integral_0^TH AGTP_{F_i}(t) dt
Target B_{E,m}(TH) uses the same functional of the pathway.
Writes results/metric_attainability.json.
"""
import json

import _env  # noqa: F401
import numpy as np
from cipo.expsum import Signal
from cipo.profiles import SpeciesRemoval
from rerun_baseline import cases, measures_for

cm, pathway, _, removal = cases()["fix_ar6"]
ms = measures_for(removal)
caps = np.array([m.max_scale for m in ms])


def rf_signal(m):
    if isinstance(m, SpeciesRemoval):
        return Signal.from_expsum(cm.rf_kernel(m.species).scaled(-m.efficiency))
    return m.flux().convolve_kernel(cm.rf_kernel("CO2"))


def pathway_rf():
    total = Signal()
    for name, emis in pathway.emissions.items():
        total = total + emis.convolve_kernel(cm.rf_kernel(name))
    return total


def per_unit(m, h):
    r = m.response_signal(cm)
    return {"CRF": -float(rf_signal(m).definite(h)), "dT": -float(r.eval(h)), "CT": -float(r.definite(h))}


out = {}
for h in (20.0, 50.0, 100.0, 150.0):
    target = {"CRF": float(pathway_rf().definite(h)), "dT": float(pathway.temperature(cm, h)),
              "CT": float(pathway.cumulative_warming(cm, h))}
    b = {m.name: per_unit(m, h) for m in ms}
    row = {}
    for metric in ("CRF", "dT", "CT"):
        bv = np.array([b[m.name][metric] for m in ms])
        avail = float(np.sum(np.clip(bv, 0, None) * caps))
        row[metric] = {
            "target": target[metric],
            "max_available": avail,
            "coverage": avail / target[metric],
            "measures_with_negative_credit": [m.name for m, x in zip(ms, bv) if x < 0],
        }
    out[f"{h:g}"] = row

(_env.OUT / "metric_attainability.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
for h, row in out.items():
    print(f"TH={h:>3s}  " + "  ".join(
        f"{k}: coverage {v['coverage']:.2f}" + (f" (negative: {','.join(v['measures_with_negative_credit'])})"
                                                if v["measures_with_negative_credit"] else "")
        for k, v in row.items()))
