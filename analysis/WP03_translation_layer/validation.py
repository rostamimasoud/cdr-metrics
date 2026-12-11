"""WP3 step 4: validation tiers 2 and 3 (Methods, Validation) and the exact parts of H1, H2.

Tier 2  alpha^(perm,s) = iGTP_s to machine precision (Proposition 1), every gas x TH.
Tier 3  |alpha^(i,s) - iGTP_s D_i| / alpha^(i,s) < 1e-12 for every gas, measure and
        horizon (Theorem 1), with alpha computed from Definition 1 (iAGTP_s / b_i,
        rpwork.translation.compensation_ratio) and the product from the two factor
        functions; D_i -> 1 as the storage time of the release families grows
        (first-order, fixed-term, constant-rate; checked for CRF, dT and CT).
        Afforestation (growth phase, storage-factor definition) and species removal (no
        storage time) are reported but not tested for the limit.
H2, first sentence: eps^M_s computed as alpha_M / alpha - 1 for every measure; its
        spread across measures must vanish to machine precision (Corollary 1).
Crossover smoothness: D_{i,dT} is not masked near the dT crossover (2026-11-16),
        so its large values there must be exact rather than round-off. For every
        family and TH, b_{i,dT} is evaluated at 40 mean storage times from 1e-7 to
        1e-2 above the crossover (the fixed-term store only up to half-way to TH,
        where b_{i,dT} has a kink); the scatter about a cubic fit, relative to the
        largest |b_{i,dT}| of that window, must stay below 1e-3.
Writes results/validation.json and results/durable_limit.csv. Exit 1 on failure.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import wp3 as C
from rpwork import translation as T
from rpwork.gases import atlas_model, load_gases

TOL = 1e-12
TAU_LIMIT = (1e3, 1e4, 1e5, 1e6, 1e7)
SMOOTH_TOL = 1e-3


def crossover_smoothness(m):
    """Largest relative scatter of b_{i,dT} about a cubic fit just above each crossover."""
    xo = pd.read_csv(C.OUT / "dT_crossover.csv")
    worst = {}
    for _, r in xo[np.isfinite(xo.tau_bar_crossover_yr)].iterrows():
        tc, h = float(r.tau_bar_crossover_yr), float(r.horizon_yr)
        top = min(1e-2, 0.5 * (h / tc - 1)) if r.family == "Delayed pulse" else 1e-2
        eps = np.geomspace(1e-7, top, 40)
        b = np.array([float(T.credits(m, C.measure(r.family, tc * (1 + e)), h)["dT"]) for e in eps])
        res = float(np.max(np.abs(b - np.polyval(np.polyfit(eps, b, 3), eps))) / np.max(np.abs(b)))
        worst[r.family] = max(worst.get(r.family, 0.0), res)
    return worst


def main() -> int:
    gases = load_gases()
    m = atlas_model(gases)
    keys = [g.key for g in gases]
    H = C.TH
    ig = {k: T.gas_factor(m, k, H, "iGTP") for k in keys}
    gm = {(k, M): T.gas_factor(m, k, H, M) for k in keys for M in ("GWP", "GTP")}
    ia = {k: m.iagtp(k, H) for k in keys}
    nonzero = [k for k in keys if np.all(ia[k] != 0)]     # trans-crotonaldehyde has RE = 0

    perm, fact, spread = 0.0, 0.0, {"GWP": 0.0, "GTP": 0.0}
    n_fact = 0
    for fam, tb in C.cells():
        iv = C.measure(fam, tb)
        if iv is None:
            continue
        d = T.storage_factor(m, iv, H, "CT")
        for k in nonzero:
            a = T.compensation_ratio(m, iv, k, H)          # Definition 1, direct
            prod = ig[k] * d                              # Theorem 1
            ok = np.isfinite(a)
            fact = max(fact, float(np.max(np.abs(prod[ok] / a[ok] - 1))))
            n_fact += int(ok.sum())
            if fam == "Permanent removal":
                perm = max(perm, float(np.max(np.abs(a / ig[k] - 1))))
            for M in ("GWP", "GTP"):
                eps_measure = gm[(k, M)] * d / a - 1        # alpha_M / alpha - 1, this measure
                eps_gas = gm[(k, M)] / ig[k] - 1            # Corollary 1
                spread[M] = max(spread[M], float(np.max(np.abs(eps_measure[ok] - eps_gas[ok]))))

    rows = []
    for fam in C.FAMILIES:
        for tau in TAU_LIMIT:
            iv = C.measure(fam, tau)
            if iv is None:
                continue
            for k in C.METRICS:
                d = T.storage_factor(m, iv, H, k)
                rows += [dict(family=fam, tau_bar_yr=tau, metric=k, horizon_yr=h, D=v) for h, v in zip(H, d)]
    lim = pd.DataFrame(rows)
    lim.to_csv(C.OUT / "durable_limit.csv", index=False, float_format="%.12g")
    release = lim[lim.family != "Afforestation"]
    top = release[release.tau_bar_yr == max(TAU_LIMIT)]
    # D - 1 should shrink roughly in proportion to 1 / tau_bar
    conv = release.assign(err=(release.D - 1).abs()).groupby(["family", "metric", "tau_bar_yr"]).err.max().unstack()

    res = dict(
        tier2_permanent_equals_iGTP_max_rel=perm,
        tier3_factorisation_max_rel=fact, tier3_factorisation_values=n_fact,
        tier3_gases=len(nonzero), tier3_cells=len(C.cells()),
        h2_eps_measure_spread_max_abs=spread,
        durable_limit_max_abs_D_minus_1_at_tau_1e7=float((top.D - 1).abs().max()),
        durable_limit_by_tau={f"{fam}|{met}": {f"{t:g}": float(v) for t, v in r.items()}
                              for (fam, met), r in conv.iterrows()},
        afforestation_D_at_tau_1e7={k: float(v) for k, v in lim[(lim.family == "Afforestation")
                                                                & (lim.tau_bar_yr == 1e7)]
                                    .groupby("metric").D.agg(lambda x: (x - 1).abs().max()).items()},
    )
    res["crossover_smoothness_max_rel_scatter"] = crossover_smoothness(m)
    passed = dict(tier2=perm < TOL, tier3_factorisation=fact < TOL,
                  crossover_smooth=max(res["crossover_smoothness_max_rel_scatter"].values()) < SMOOTH_TOL,
                  tier3_durable_limit=res["durable_limit_max_abs_D_minus_1_at_tau_1e7"] < 1e-3,
                  h2_measure_independent=max(spread.values()) < TOL)
    res["passed"] = passed
    (C.OUT / "validation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0 if all(passed.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
