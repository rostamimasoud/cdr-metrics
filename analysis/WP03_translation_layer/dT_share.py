"""Share of the WP2 draws in which a store has turned to net warming under dT by TH.

For every cell (measure i, tau_bar, TH) this counts the WP2 draws with b_{i,dT}(TH) <= 0,
i.e. draws in which D_{i,dT} is undefined (storage-by-metric remark, Methods). It is the measure of
how close a cell is to the dT crossover once the parameter uncertainty is taken into
account: the durability factor U[0.5, 2] (upstream fig4 SPECS) moves the crossover by up
to a factor of two, the climate parameters by less.

No cell is masked on the basis of this share. Near the
crossover D_{i,dT} grows without bound; the values are exact, not round-off
(validation.py, crossover_smoothness), and they are what the storage-by-metric remark states. The
share is reported next to the central value so that a reader can see how often the
store has already turned to net warming.

The draws are the WP2 draws (WP02 params.atlas_specs, same sampler, seed and number).
Only draws in which the store exists (afforestation cannot reach every perturbed
storage time) and b_{i,CT} > 0 are counted, as in uncertainty.py.
"""
from __future__ import annotations

from multiprocessing import Pool

import numpy as np

import wp3 as C
from rpwork import translation as T
from rpwork.gases import atlas_model, load_gases

_G = {}


def _init(horizons):
    gases = load_gases()
    _G["model"] = atlas_model(gases)
    _G["specs"] = C.P2.atlas_specs(gases)
    _G["H"] = np.asarray(horizons, dtype=float)


def _one(row):
    v = C.P2.values_from_unit(_G["specs"], row)
    m = C.P2.perturbed_model(_G["model"], _G["specs"], v)
    H, out = _G["H"], []
    for fam, tb in C.cells():
        iv = C.measure(fam, tb, v["durability"])
        if iv is None:
            out.append(np.full((2, len(H)), np.nan))
        else:
            b = T.credits(m, iv, H)
            out.append(np.array([b["dT"], b["CT"]]))
    return np.array(out)                                   # cells x (b_dT, b_CT) x H


def undefined_share(horizons):
    """Per cell of C.cells() and horizon: share of the WP2 draws with b_{i,dT} <= 0, and
    the number of draws counted. Returns (share, n), both cells x horizons."""
    specs = C.P2.atlas_specs(load_gases())
    u = C.P2.unit_draws(specs, C.A2.N_DRAWS, C.A2.SEED)
    with Pool(4, initializer=_init, initargs=(np.asarray(horizons, dtype=float),)) as pool:
        b = np.stack(pool.map(_one, list(u), chunksize=8))   # n x cells x 2 x H
    counted = b[:, :, 1] > 0                                 # store exists and D_CT defined
    undef = counted & ~(b[:, :, 0] > 0)
    n = counted.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(n > 0, undef.sum(axis=0) / n, np.nan)
    return share, n
