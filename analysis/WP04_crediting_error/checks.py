"""WP4 independent checks (results/checks.json). Each check is a number with a pass rule.

 1 baseline_cost        baseline agricultural case, unscaled caps, CT 100 yr, with this
                       script's solver: 1.270 trillion USD (WP01 baseline, AR6M non-fossil).
 2 k_scaling           CT 100 yr IRF cost of the NZ pathway that defines k (SSP4-3.4) is
                       exactly k x the baseline cost: same b, B_E scaled by k, caps and cost
                       reference scales scaled by k, so alpha* scales by k and C by k.
 3 nodes               pathway emission rate at every 2025-2050 node equals the projection
                       value / AR5 GWP100 (mass), and after 2050 the SSP ratio rule.
 4 energy_gas_only     energy has no non-fossil CH4, so its gas-only rows equal the
                       non-fossil rows.
 5 rule_neutral        under the rule, each portfolio's credit counted by TH equals the GWP100
                       target (the rule reports neutrality).
 6 pulse_identity      a single CO2 pulse offset with permanent removal under the rule is
                       exactly IRF-neutral (E_CT = 1); a CH4 pulse gives GWP100/iGTP(TH).
 7 decomposition       E_CT = target factor x store factor and (t0) target factor = timing x
                       gas-metric factor, to round-off.
 8 cotemporal_co2      co-temporal deployment: a CO2-only pathway offset with
                       permanent removal under the rule is exactly IRF-neutral, for the NZ
                       energy CO2 pathway at every TH.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from cipo.pathways import EmissionPathway, pulse
from cipo.profiles import PermanentRemoval, PowerCost

import crediting_error as CE
import nz_data as D
import wp4 as W
from rpwork import AR6M
from rpwork import crediting as K
from rpwork import metrics as Mt
from rpwork import models as M


def main() -> int:
    out, ok = {}, True
    cm = AR6M()
    k = CE.load_k()
    # 1, 2
    case = M.agriculture_case(model=cm)
    ms = case.measures
    mp = Mt.MetricPortfolio(cm, ms, case.pathway, 100.0, "CT")
    a0, *_ = CE.solve(ms, mp.cooling_vector(), mp.cumulative_warming(), mp.caps())
    c0 = mp.cost(a0)
    msk = M.with_caps_scaled(ms, k)
    p = D.sector_pathway("agriculture", "SSP4-3.4")
    mpk = Mt.MetricPortfolio(cm, msk, p, 100.0, "CT")
    ak, *_ = CE.solve(msk, mpk.cooling_vector(), mpk.cumulative_warming(), mpk.caps())
    out["baseline_cost_trillion_usd"] = c0 / 1e12
    out["k_scaling_rel_error"] = mpk.cost(ak) / (k * c0) - 1.0
    out["k_scaling_alpha_rel_error"] = float(np.max(np.abs(ak / (k * a0) - 1.0)))
    ok &= abs(round(c0 / 1e12, 3) - 1.270) < 1e-9 and abs(out["k_scaling_rel_error"]) < 1e-9
    # 3
    worst = 0.0
    for sector in W.SECTORS:
        proj = D.sector_projection(sector)
        for sc in D.scenarios(sector):
            pw = D.sector_pathway(sector, sc)
            for sp, series in proj.items():
                emis = pw.emissions[sp]
                for y in range(W.BASE_YEAR, W.PROJ_LAST_YEAR + 1):
                    want = D.to_mass(sp, series[y])
                    worst = max(worst, abs(float(emis.eval(float(y - W.BASE_YEAR))) / want - 1.0))
                v50 = D.to_mass(sp, series[W.PROJ_LAST_YEAR])
                for y in (2060, 2080, 2100, 2150, 2224):
                    t = float(y - W.BASE_YEAR)
                    if sector == "agriculture" and sp == "CH4":
                        r = D.ssp_ratios().loc[sc]
                        want = v50 * float(np.interp(min(y, 2100), r.index.astype(float), r.values))
                    else:
                        want = v50
                    worst = max(worst, abs(float(emis.eval(t)) / want - 1.0))
    out["nodes_max_rel_error"] = worst
    ok &= worst < 1e-12
    # 4
    irf = pd.read_csv(W.OUT / "irf_optimum.csv")
    rule = pd.read_csv(W.OUT / "rule_portfolios.csv")
    num = [c for c in rule.columns if rule[c].dtype.kind == "f"]
    e = rule[rule.sector == "energy"]
    a, b = e[e.ch4 == "non_fossil"][num].to_numpy(), e[e.ch4 == "gas_only"][num].to_numpy()
    out["energy_gas_only_max_abs_diff"] = float(np.nanmax(np.abs(a - b) / np.maximum(np.abs(a), 1e-300)))
    ok &= out["energy_gas_only_max_abs_diff"] < 1e-12
    # 5
    names = [m.name for m in M.net_zero_measures()]
    worst = 0.0
    cr = pd.read_csv(W.OUT / "irf_credit_per_rule_credit.csv")
    keys = ["sector", "scenario", "ch4", "horizon_yr", "deploy"]
    for sector in W.SECTORS:
        msr = M.with_caps_scaled(W.measure_list(sector), k)
        cols = [f"alpha_{m.name}_Mt" for m in msr]
        for (rl, g), grp in rule[(rule.sector == sector) & rule.feasible].groupby(["rule", "gwp"]):
            c = cr[cr.schedule_gwp.isin(["-", g])].drop_duplicates(keys)
            m_ = grp.merge(c, on=keys, how="left")
            cv = m_[[f"credit_{rl}_{g}_{m.name}" for m in msr]].to_numpy()
            cred = np.sum(m_[cols].to_numpy() * M.MT * cv, axis=1)
            worst = max(worst, float(np.max(np.abs(cred / (m_.rule_target_Gt.to_numpy() * M.GT) - 1.0))))
    out["rule_credited_vs_target_max_rel"] = worst
    ok &= worst < 1e-9
    del names
    # 6
    perm = [PermanentRemoval(cost_model=PowerCost(0.15, 1.6, 1e12), name="perm")]
    res = {}
    for sp, h in (("CO2", 100.0), ("CO2", 20.0), ("CH4", 100.0), ("N2O", 100.0)):
        pw = EmissionPathway({sp: pulse(1e9)})
        q = Mt.MetricPortfolio(cm, perm, pw, h, "CT")
        alpha = K.target(pw, h, "AR5") / K.credit_vector(perm, "lashof", "AR5")[0]
        e_ct = alpha * q.cooling_vector()[0] / q.cumulative_warming()
        res[f"{sp}_{int(h)}"] = dict(E_CT=e_ct, expected=K.GWP100["AR5"][sp] / float(cm.igtp(sp, h)))
    out["pulse_identity"] = res
    ok &= all(abs(v["E_CT"] / v["expected"] - 1) < 1e-12 for v in res.values())
    # 7
    tg = pd.read_csv(W.OUT / "target_compare.csv")
    worst = float(rule.split_check.abs().max())
    for g in K.GWP_SETS:
        worst = max(worst, float((tg[f"target_factor_t0_{g}"] / (tg.timing_factor * tg[f"gas_metric_factor_{g}"]) - 1).abs().max()))
    out["decomposition_max_rel"] = worst
    ok &= worst < 1e-12
    # 8
    pco2 = M.species_pathway(D.sector_pathway("energy", "WEM-central"), ["CO2"])
    rperm = PermanentRemoval().response_signal(cm)
    worst = 0.0
    for h in W.HORIZONS:
        for g in K.GWP_SETS:
            sched = K.schedule(pco2, h, g)
            bperm = -float(K.scheduled_response(rperm, sched).definite(h))
            e_ct = K.target(pco2, h, g) * bperm / Mt.target(cm, pco2, "CT", h)
            worst = max(worst, abs(e_ct - 1.0))
    out["cotemporal_co2_max_abs_E_minus_1"] = worst
    ok &= worst < 1e-10
    out["all_pass"] = bool(ok)
    W.write_json(W.OUT / "checks.json", out)
    for kk, v in out.items():
        print(f"  {kk}: {v}")
    print("checks done" if ok else "checks FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
