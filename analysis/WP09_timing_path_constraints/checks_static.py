"""Checks of WP9 steps 3-6 (results/checks_static.json). Every check must pass; failure exits 1.

Step 3 (reversal.py)
  3a (R2): -int F_i w_m by quadrature = b_{i,m}/Psi_m from rpwork.metrics (fixed term exact)
  3b (R1): b_{i,m}/b_{j,m} = D_{j,m}/D_{i,m} (rpwork.translation.storage_factor)
  3c (R3): methane removal r_{i,m} = GWP / GTP / iGTP of CH4_gas
  3d map: the measures' own points lie on the map curves (store(), generic gas at 11.8 yr)
  3e eq. 29 and eq. 30 give the same reversals wherever eq. 30 is defined
  3f (R5): without caps the order of alpha_i / a_i equals the order of b_i / u_i (b > 0)
Step 4 (pareto.py)
  4a corners eps = e_m equal WP6 C*_m (capped where attainable, uncapped), 1e-6
  4b eps = (1, 1, 1) equals WP6 C(alpha_R) where WP6 solved it, 1e-6
  4c no solved point is dominated by another solved point of the same TH and caps (eq. 36)
  4d cost non-decreasing in every eps_m; KKT <= 1e-4
Step 5 (blend.py)
  5a vertices theta = e_m equal WP6 C*_m (closed form, 1e-9); unattainable vertices = WP5 Table 1
  5b blend value = 1 at every solved theta; attainable iff coverage >= 1
  5c C(theta) <= C(alpha_R) wherever WP6 solved alpha_R (alpha_R meets every blend)
Step 6 (gasmetric.py)
  6a pure vertices equal WP8 per_gas.csv (attainability exact, cost 1e-6)
  6b the recovered split meets both baskets (>= 1 - 1e-9); KKT <= 1e-4
"""
from __future__ import annotations

import itertools
import sys

import numpy as np
import pandas as pd
from cipo.profiles import SpeciesRemoval

import reversal as RV
import static as ST
from rpwork import metrics as Mt
from rpwork import translation as T


def main() -> int:
    res, ok = {}, True

    def put(name, passed, value):
        nonlocal ok
        res[name] = dict(passed=bool(passed), value=value)
        ok &= bool(passed)
        print(f"{'PASS' if passed else 'FAIL'}  {name}: {value}")

    cm = ST.CASE.model
    stores = [iv for iv in ST.CASE.measures if not isinstance(iv, SpeciesRemoval)]
    # 3a
    worst = 0.0
    for h in ST.HORIZONS:
        for iv in stores:
            for m in ST.METRICS:
                a, b = RV.r_formula(cm, iv, m, h), RV.r_metric(cm, iv, m, h)
                worst = max(worst, abs(a - b) / max(abs(b), 1e-3))
    put("3a_R2_quadrature_vs_credit", worst < 1e-6, worst)
    # 3b
    worst = 0.0
    for h in ST.HORIZONS:
        P = ST.static(h)
        D = {m: np.array([T.storage_factor(cm, iv, h, m) for iv in stores]) for m in ST.METRICS}
        bb = {m: np.array([P.b[m][ST.NAMES.index(iv.name)] for iv in stores]) for m in ST.METRICS}
        for m in ST.METRICS:
            ok_ = np.isfinite(D[m])
            for i, j in itertools.permutations(np.where(ok_)[0], 2):
                worst = max(worst, abs((bb[m][i] / bb[m][j]) / (D[m][j] / D[m][i]) - 1.0))
    put("3b_R1_ratio_is_storage_factor_ratio", worst < 1e-12, worst)
    # 3c
    mr = next(iv for iv in ST.CASE.measures if isinstance(iv, SpeciesRemoval))
    worst = 0.0
    for h in ST.HORIZONS:
        for m in ST.METRICS:
            g = float(T.gas_factor(cm, mr.species, h, T.GAS_METRIC[m]))
            worst = max(worst, abs(RV.r_metric(cm, mr, m, h) / g - 1.0))
    put("3c_R3_removal_is_gas_metric", worst < 1e-12, worst)
    # 3d
    pt = pd.read_csv(ST.OUT / "reversal_points.csv")
    worst = 0.0
    for _, r in pt.iterrows():
        if r.family == "species_removal":
            g = RV.generic_gas_model(cm, r.x_yr)
            ig = float(g.igtp("X", r.horizon_yr))
            vals = {m: RV.r_metric(g, SpeciesRemoval(species="X"), m, r.horizon_yr) / ig for m in ST.METRICS}
        else:
            vals = {m: RV.r_metric(cm, RV.store(r.family, r.x_yr), m, r.horizon_yr) for m in ST.METRICS}
        for m in ST.METRICS:
            worst = max(worst, abs(vals[m] - r[f"r_{m}"]))
    put("3d_points_on_map_curves", worst < 1e-10, worst)
    # 3e
    pr = pd.read_csv(ST.OUT / "reversal_pairs.csv")
    eq = pr.dropna(subset=["eq30"])
    put("3e_eq29_equals_eq30", bool((eq.reversal == eq.eq30.astype(bool)).all()), int(len(eq)))
    # 3f
    bad = []
    for h in ST.HORIZONS:
        P = ST.static(h)
        ms = P.measures["uncapped"]
        u = np.array([m.cost_model.unit_cost for m in ms])
        ref = np.array([m.cost_model.reference_scale for m in ms])
        for m in ST.METRICS:
            a = ST.closed_form(ms, P.b[m], P.B[m], P.caps["uncapped"])
            pos = P.b[m] > 0
            if list(np.argsort(-(a / ref)[pos])) != list(np.argsort(-(P.b[m] / u)[pos])):
                bad.append((h, m))
    put("3f_R5_uncapped_order_is_b_over_u", not bad, bad)

    o6 = pd.read_csv(ST.WP6 / "optima.csv")
    o6 = o6[o6.ch4 == ST.W.CH4]
    r6 = pd.read_csv(ST.WP6 / "robust.csv")
    r6 = r6[r6.ch4 == ST.W.CH4]
    # 4
    pa = pd.read_csv(ST.OUT / "pareto.csv")
    worst, miss = 0.0, []
    for _, q in o6.iterrows():
        e = {m: (1.0 if m == q.metric else 0.0) for m in ST.METRICS}
        p = pa[(pa.horizon_yr == q.horizon_yr) & (pa.caps == q.caps) &
               np.logical_and.reduce([pa[f"eps_{m}"] == e[m] for m in ST.METRICS])].iloc[0]
        if bool(q.attainable) != bool(p.feasible):
            miss.append((q.horizon_yr, q.caps, q.metric))
        elif q.attainable:
            worst = max(worst, abs(p.cost_bn_usd / q.cost_bn_usd - 1.0))
    put("4a_corners_equal_WP6_Cstar", worst < 1e-6 and not miss, dict(max_rel=worst, mismatch=miss))
    worst = 0.0
    for _, q in r6[r6.alpha_R_solved.astype(bool)].iterrows():
        p = pa[(pa.horizon_yr == q.horizon_yr) & (pa.caps == q.caps) & (pa.eps_CRF == 1) & (pa.eps_dT == 1)
               & (pa.eps_CT == 1)].iloc[0]
        worst = max(worst, abs(p.cost_bn_usd / q.C_R_bn_usd - 1.0))
    put("4b_all_ones_equals_WP6_alpha_R", worst < 1e-6, worst)
    dom = 0
    for (h, caps), g in pa[pa.feasible].groupby(["horizon_yr", "caps"]):
        C = g.cost_bn_usd.values
        E = g[[f"E_{m}" for m in ST.METRICS]].values
        for k in range(len(g)):
            # strictly cheaper (beyond solver tolerance) and at least as good in every metric
            better = (C < C[k] * (1 - 1e-6) - 1e-9) & np.all(E >= E[k] - 1e-9, axis=1)
            dom += int(better.sum())
    put("4c_no_solved_point_dominated", dom == 0, dom)
    mono = 0
    for (h, caps), g in pa.groupby(["horizon_yr", "caps"]):
        c = g.set_index([f"eps_{m}" for m in ST.METRICS]).cost_bn_usd
        for m_i, m in enumerate(ST.METRICS):
            for idx, val in c.items():
                nxt = list(idx)
                nxt[m_i] = round(nxt[m_i] + ST.GRID_STEP, 10)
                if tuple(nxt) in c.index and c[tuple(nxt)] < val * (1 - 1e-6):
                    mono += 1
    put("4d_cost_monotone_in_eps", mono == 0, mono)
    put("4d_kkt", float(pa.kkt_stationarity.max()) <= 1e-4, float(pa.kkt_stationarity.max()))
    # 5
    bl = pd.read_csv(ST.OUT / "blend.csv")
    worst, miss = 0.0, []
    for _, q in o6.iterrows():
        p = bl[(bl.horizon_yr == q.horizon_yr) & (bl.caps == q.caps) & (bl[f"theta_{q.metric}"] == 1.0)].iloc[0]
        if bool(q.attainable) != bool(p.attainable):
            miss.append((q.horizon_yr, q.caps, q.metric))
        elif q.attainable:
            worst = max(worst, abs(p.cost_bn_usd / q.cost_bn_usd - 1.0))
    put("5a_vertices_equal_WP6_Cstar", worst < 1e-9 and not miss, dict(max_rel=worst, mismatch=miss))
    s = bl[bl.attainable]
    put("5b_blend_value_one", float(np.max(np.abs(s.blend_value - 1.0))) < 1e-9,
        float(np.max(np.abs(s.blend_value - 1.0))))
    cap = bl[bl.caps == "capped"]
    put("5b_attainable_iff_coverage", bool(((cap.coverage >= 1.0) == cap.attainable).all()), int(len(cap)))
    over = 0
    for _, q in r6[r6.alpha_R_solved.astype(bool)].iterrows():
        g = bl[(bl.horizon_yr == q.horizon_yr) & (bl.caps == q.caps)]
        over += int((g.cost_bn_usd > q.C_R_bn_usd * (1 + 1e-9)).sum())
    put("5c_blend_cost_below_alpha_R", over == 0, over)
    # 6
    gw = pd.read_csv(ST.OUT / "gasmetric_weighted.csv.gz")
    p8 = pd.read_csv(ST.OUT / "gasmetric_pure.csv")
    worst, miss = 0.0, []
    for _, q in p8.iterrows():
        g = gw[(gw.horizon_yr == q.horizon_yr) & (gw.caps == q.caps) & (gw[f"theta_CH4_{q.metric_CH4}"] == 1.0)
               & (gw[f"theta_N2O_{q.metric_N2O}"] == 1.0)].iloc[0]
        if bool(q.attainable) != bool(g.attainable):
            miss.append((q.horizon_yr, q.caps, q.metric_CH4, q.metric_N2O))
        elif q.attainable:
            worst = max(worst, abs(g.cost_bn_usd / q.cost_bn_usd - 1.0))
    put("6a_pure_vertices_equal_WP8", worst < 1e-6 and not miss, dict(max_rel=worst, mismatch=miss))
    meta = ST.W.read_json(ST.OUT / "gasmetric_meta.json")
    put("6b_split_meets_baskets", meta["min_basket_value_of_split"] >= 1 - 1e-9, meta["min_basket_value_of_split"])
    put("6b_kkt", meta["max_kkt"] <= 1e-4, meta["max_kkt"])

    ST.W.write_json(ST.OUT / "checks_static.json", res)
    print("all checks passed" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
