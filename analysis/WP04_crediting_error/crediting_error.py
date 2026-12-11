"""WP4 steps 3-4: error of current crediting practice (Methods, current-crediting rules).

For each sector (agriculture: nine SSP pathways; energy: one), methane case
(non-fossil main, gas-only sensitivity), horizon TH in {20, ..., 150}, cap variant
(scaled caps; no caps) and deployment:

  cotemporal  (main) every measure's total alpha_i is spread over [0, TH] along
              s(t) = e(t) / int_0^TH e, e the GWP100 CO2-e emission rate (AR5 or AR6,
              the same set as the rule), so the yearly credited amount equals e(t)
  t0          (note) everything deployed at t = 0 (option A of the project)

  IRF   least cost s.t. sum_i alpha_i b_i >= B_E,CT(TH), b_i the CT cooling of one unit
        deployed as above (the impulse-response problem, same schedule as the rule)
  rule  least cost s.t. sum_i alpha_i c_i >= GWP100 CO2-e emission over [0, TH],
        c_i the credit of current practice counted by TH (rpwork.crediting.credit_issued): Moura-Costa yearly crediting of temporary stores (0.0182 per
        tonne-year, issued by TH for this deployment), Lashof's credit of the store's whole
        storage path, 1 for permanent removal, GWP100 for methane removal; GWP100 set AR5 or AR6.

The rule portfolio is put back into the IRF model and evaluated as the IRF portfolio
is: E_CT = alpha.b / B_E (1 = neutral), cost, residual warming int_0^TH dT_net^2 dt
(the quadratic residual-warming form), dT_net(TH), peak |dT_net| on [0, TH]. Exact split:
  E_CT = target factor x store factor,
  target factor = T_rule b_perm / B_E   (what permanent removal on the same schedule
                                         would deliver: gas metric and, for t0, timing)
  store factor  = alpha.b / (alpha.c b_perm)   (IRF cooling per credited tonne, relative
                                                to permanent removal)
Costs are charged on each measure's total deployment (Methods); caps act
on the total.

Both problems are solved with the closed form of the common power cost (cipo
Portfolio.analytic_power_cost_solution, for any credit vector), which is reported,
and independently with rpwork.solvers.min_cost (KKT-checked); the two must agree
(cost to 1e-9 relative, alpha to 1e-4; see COST_RTOL). A problem not attainable
within the caps is reported with its coverage and
solved again without caps.

Outputs (results/): irf_optimum.csv, rule_portfolios.csv, credits_per_unit.csv,
target_compare.csv, gas_factor_error.csv, crediting_meta.json.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from cipo.profiles import PermanentRemoval

import nz_data as D
import wp4 as W
from rpwork import AR6M
from rpwork import crediting as K
from rpwork import fastint as F
from rpwork import metrics as Mt
from rpwork import models as M
from rpwork import solvers as S
from rpwork import translation as T

GT, MT_ = M.GT, M.MT
DEPLOY = ("cotemporal", "t0")
#: Agreement of the numerical solver with the closed form. The closed form is exact; SLSQP stops on
#: a flat objective, so its alpha differs by up to ~1e-5 (relative) while its cost is higher by only
#: ~1e-12, the square of that. The check is on cost; alpha gets a loose bound (the upstream test of
#: the optimiser uses rtol 1e-5 on alpha).
COST_RTOL, ALPHA_RTOL = 1e-9, 1e-4
GRID = 2001            # peak |dT_net| grid, as cipo Portfolio.peak_deviation


def load_k() -> float:
    """adopted k (caps_k_confirmed.json), checked against caps.py's recomputation."""
    conf = W.read_json(W.K_CONFIRMED)
    rec = W.read_json(W.K_FILE)["candidates"][conf["choice"]]
    if abs(rec / conf["k"] - 1.0) > 1e-9:
        raise RuntimeError(f"k recomputed {rec} differs from the confirmed {conf['k']}")
    return float(conf["k"])


def closed_form(measures, b, B, caps):
    """Least cost for the common power cost, one constraint b.alpha >= B (bisection on lambda)."""
    cms = [m.cost_model for m in measures]
    gam = {c.gamma for c in cms}
    assert len(gam) == 1
    expo = 1.0 / (gam.pop() - 1.0)
    u = np.array([c.unit_cost for c in cms])
    ref = np.array([c.reference_scale for c in cms])
    bp = np.maximum(b, 0.0)

    def alpha_of(lam):
        return np.minimum(ref * np.power(lam * bp / u, expo), caps)

    lo, hi = 0.0, 1.0
    while alpha_of(hi) @ b < B:
        hi *= 2.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if alpha_of(mid) @ b < B else (lo, mid)
    return alpha_of(0.5 * (lo + hi))


def solve(measures, b, B, caps):
    """(closed-form alpha, solver KKT stationarity, max relative alpha difference,
    relative cost difference solver - closed form), or None if unattainable within the caps."""
    fin = np.isfinite(caps)
    if np.all(fin) and float(np.maximum(b, 0) @ caps) < B:
        return None
    sol = S.min_cost(measures, [(b, B)], upper=caps)
    alpha_cf = closed_form(measures, b, B, caps)
    pos = alpha_cf > 0
    diff = float(np.max(np.abs(sol.alpha[pos] - alpha_cf[pos]) / alpha_cf[pos]))
    c_cf = S.total_cost(measures, alpha_cf)
    dcost = (sol.cost - c_cf) / c_cf
    if np.any(sol.alpha[~pos] > 1e-9 * np.max(alpha_cf)) or diff > ALPHA_RTOL or abs(dcost) > COST_RTOL \
            or float(b @ alpha_cf) < B * (1 - 1e-12):
        raise S.SolverError(f"solver and closed form disagree: alpha {diff:.2e}, cost {dcost:.2e}")
    return alpha_cf, float(sol.kkt["stationarity"]), diff, dcost


class Deployment:
    """Unit temperature responses of the measures under one deployment, for one TH."""

    def __init__(self, cm, measures, horizon, dte, sched=None):
        base = [m.response_signal(cm) for m in measures]
        perm = PermanentRemoval().response_signal(cm)
        if sched is not None:
            base = [K.scheduled_response(r, sched) for r in base]
            perm = K.scheduled_response(perm, sched)
        self.h, self.R, self.dte = float(horizon), base, dte
        self.b = np.array([-float(r.definite(horizon)) for r in base])
        self.b_perm = -float(perm.definite(horizon))
        self.Q = F.Quadratic(dte, base, horizon)
        self.t = np.linspace(0.0, horizon, GRID)
        self.dte_t = dte.eval(self.t)
        self.R_t = np.array([r.eval(self.t) for r in base])

    def evaluate(self, measures, alpha, be) -> dict:
        net = self.dte_t + alpha @ self.R_t
        dev = self.Q(alpha)
        return dict(cost_bn_usd=S.total_cost(measures, alpha) / 1e9, E_CT=float(alpha @ self.b) / be,
                    CT_residual_K_yr=be - float(alpha @ self.b), residual_warming_K2_yr=dev,
                    residual_warming_share=dev / self.Q.c0,      # W(alpha) / W(0), no-action = 1
                    rms_dT_net_mK=1e3 * np.sqrt(max(dev, 0.0) / self.h),
                    dT_net_TH_mK=1e3 * float(net[-1]), peak_abs_dT_net_mK=1e3 * float(np.max(np.abs(net))))


def portfolio_cols(names, alpha, b, be, caps):
    out = {f"alpha_{n}_Mt": a / MT_ for n, a in zip(names, alpha)}
    out.update({f"share_{n}": a * bi / be for n, a, bi in zip(names, alpha, b)})
    out.update({f"at_cap_{n}": bool(np.isfinite(c) and a >= c * (1 - 1e-6)) for n, a, c in zip(names, alpha, caps)})
    return out


def gas_rows(cm, pathway, by_gas, key, h, be_tot):
    """Gas-factor error: sum_s w_s |eps^GWP_s(TH)|, w_s = share of gas s in B_E."""
    be_s = {s: Mt.target(cm, ps, "CT", h) for s, ps in by_gas.items()}
    gr = dict(key, B_E_CT=be_tot, sum_check=sum(be_s.values()) / be_tot - 1.0)
    tot = 0.0
    for s, v in be_s.items():
        eps = float(T.translation_error(cm, s, h, "GWP"))
        gr[f"w_{s}"], gr[f"eps_GWP_{s}"] = v / be_tot, eps
        tot += v / be_tot * abs(eps)
    gr["weighted_abs_eps_GWP"] = tot
    return gr


def target_row(cm, pathway, key, h, be_tot, b_perm_cot):
    """GWP100 target against the permanent-removal equivalent, split exactly:
    t0:          T_rule / (B_E/Psi) = timing factor x gas-metric factor
                 timing = sum_s iGTP_s E_s / (B_E/Psi) (>= 1: GWP treats every tonne in
                 [0, TH] as emitted at t = 0), gas-metric = sum_s GWP_s E_s / sum_s iGTP_s E_s
    cotemporal:  T_rule b_perm,sched / B_E (permanent removal deployed with the emissions)."""
    psi = float(cm.iagtp("CO2", h))
    pulse_eq = sum(float(cm.igtp(s, h)) * float(pathway.total_emission(s, h)) for s in pathway.species())
    tr = dict(key, B_E_CT=be_tot, permanent_equivalent_Gt=be_tot / psi / GT,
              pulse_equivalent_Gt=pulse_eq / GT, timing_factor=pulse_eq / (be_tot / psi))
    for g in K.GWP_SETS:
        tg = K.target(pathway, h, g)
        tr[f"gwp100_target_{g}_Gt"] = tg / GT
        tr[f"gas_metric_factor_{g}"] = tg / pulse_eq
        tr[f"target_factor_t0_{g}"] = tg / (be_tot / psi)
        tr[f"target_factor_cotemporal_{g}"] = tg * b_perm_cot[g] / be_tot
        for s, v in K.target_by_gas(pathway, h, g).items():
            tr[f"gwp100_target_{g}_{s}_Gt"] = v / GT
    return tr


def run_case(sector, scenario, ch4, pathway, cm, measures_capped, out):
    names = [m.name for m in measures_capped]
    variants = {"capped": measures_capped, "uncapped": M.without_caps(measures_capped)}
    by_gas = {s: M.species_pathway(pathway, [s]) for s in pathway.species()}   # built once: response cache
    dte = pathway.response(cm)
    for h in W.HORIZONS:
        key = dict(sector=sector, scenario=scenario, ch4=ch4, horizon_yr=h)
        be = Mt.target(cm, pathway, "CT", h)
        out["gas"].append(gas_rows(cm, pathway, by_gas, key, h, be))
        # deployments: t0 (one, GWP-independent) and cotemporal (schedule from each GWP set)
        deps = {("t0", "-"): Deployment(cm, measures_capped, h, dte)}
        scheds = {("t0", "-"): None}
        for g in K.GWP_SETS:
            scheds[("cotemporal", g)] = K.schedule(pathway, h, g)
            deps[("cotemporal", g)] = Deployment(cm, measures_capped, h, dte, scheds[("cotemporal", g)])
        out["tgt"].append(target_row(cm, pathway, key, h, be, {g: deps[("cotemporal", g)].b_perm for g in K.GWP_SETS}))
        for (dep, sg), dp in deps.items():
            # credit counted by TH per unit (item 13a): Moura-Costa yearly crediting depends on the
            # deployment date, so it is computed for this deployment and TH
            credits = {(r, g): K.credit_vector_issued(measures_capped, r, g, h, scheds[(dep, sg)])
                       for r in K.RULES for g in K.GWP_SETS if dep == "t0" or g == sg}
            crow = dict(key, deploy=dep, schedule_gwp=sg,
                        **{f"irf_per_unit_{n}": bi / dp.b_perm for n, bi in zip(names, dp.b)})
            for (r, g), c in credits.items():
                crow.update({f"credit_{r}_{g}_{n}": ci for n, ci in zip(names, c)})
            out["cred"].append(crow)
            for var, measures in variants.items():
                caps = np.array([np.inf if m.max_scale is None else float(m.max_scale) for m in measures])
                cov = float(np.maximum(dp.b, 0) @ caps) / be
                base = dict(key, deploy=dep, caps=var, B_E_CT=be, coverage_CT=cov)
                irf = solve(measures, dp.b, be, caps)
                ri = dict(base, schedule_gwp=sg, feasible=irf is not None)
                if irf is not None:
                    alpha, kkt, diff, dcost = irf
                    ri.update(dp.evaluate(measures, alpha, be), kkt_stationarity=kkt, closed_form_diff=diff,
                              closed_form_cost_diff=dcost, **portfolio_cols(names, alpha, dp.b, be, caps))
                out["irf"].append(ri)
                for (rule, g), c in credits.items():
                    if dep == "cotemporal" and g != sg:
                        continue                     # schedule and target use the same GWP set
                    tgt = K.target(pathway, h, g)
                    rr = dict(base, rule=rule, gwp=g, rule_target_Gt=tgt / GT,
                              rule_coverage=float(c @ caps) / tgt if np.all(np.isfinite(caps)) else np.inf)
                    sol = solve(measures, c, tgt, caps)
                    rr["feasible"] = sol is not None
                    if sol is not None:
                        alpha, kkt, diff, dcost = sol
                        ev = dp.evaluate(measures, alpha, be)
                        rr.update(ev, kkt_stationarity=kkt, closed_form_diff=diff, closed_form_cost_diff=dcost,
                                  **portfolio_cols(names, alpha, dp.b, be, caps))
                        rr["target_factor"] = tgt * dp.b_perm / be
                        rr["store_factor"] = float(alpha @ dp.b) / (float(alpha @ c) * dp.b_perm)
                        rr["split_check"] = rr["target_factor"] * rr["store_factor"] / ev["E_CT"] - 1.0
                        if ri["feasible"]:
                            rr["cost_ratio"] = ev["cost_bn_usd"] / ri["cost_bn_usd"]
                            rr["residual_warming_ratio"] = ev["residual_warming_K2_yr"] / ri["residual_warming_K2_yr"]
                            rr["rms_diff_mK"] = ev["rms_dT_net_mK"] - ri["rms_dT_net_mK"]
                            # scale-free and defined when the IRF optimum tracks almost perfectly
                            # (W_IRF -> 0 makes the ratio above ill-conditioned)
                            rr["residual_share_diff"] = ev["residual_warming_share"] - ri["residual_warming_share"]
                    out["rule"].append(rr)


def credits_table(measures):
    rows = []
    for m in measures:
        r = dict(measure=m.name, mean_storage_time_yr=m.mean_storage_time)
        for rule in K.RULES:
            for g in K.GWP_SETS:
                r[f"credit_{rule}_{g}"] = K.credit(m, rule, g)
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> int:
    t0 = time.time()
    W.OUT.mkdir(exist_ok=True)
    k = load_k()
    out = {x: [] for x in ("irf", "rule", "gas", "tgt", "cred")}
    for sector in W.SECTORS:
        measures = M.with_caps_scaled(W.measure_list(sector), k)
        for sc in D.scenarios(sector):
            p = D.sector_pathway(sector, sc)
            for ch4 in W.CH4_CASES:
                run_case(sector, sc, ch4, p, AR6M(ch4=ch4), measures, out)
                print(f"  {sector:11s} {sc:13s} {ch4:10s} done ({time.time() - t0:.0f} s)", flush=True)
    irf, rule = pd.DataFrame(out["irf"]), pd.DataFrame(out["rule"])
    irf.to_csv(W.OUT / "irf_optimum.csv", index=False)
    rule.to_csv(W.OUT / "rule_portfolios.csv", index=False)
    pd.DataFrame(out["gas"]).to_csv(W.OUT / "gas_factor_error.csv", index=False)
    pd.DataFrame(out["tgt"]).to_csv(W.OUT / "target_compare.csv", index=False)
    pd.DataFrame(out["cred"]).to_csv(W.OUT / "irf_credit_per_rule_credit.csv", index=False)
    credits_table(M.with_caps_scaled(W.measure_list("energy"), k)).to_csv(W.OUT / "credits_per_unit.csv", index=False)
    feas = pd.concat([irf.assign(rule="IRF", gwp="-"), rule])
    inf = feas[(feas.caps == "capped") & ~feas.feasible].groupby(["deploy", "sector", "rule", "gwp", "horizon_yr"]).size()
    meta = dict(k=k, n_irf=len(irf), n_rule=len(rule),
                max_kkt=float(feas.kkt_stationarity.max()), max_closed_form_diff=float(feas.closed_form_diff.max()),
                max_closed_form_cost_diff=float(feas.closed_form_cost_diff.abs().max()),
                infeasible_capped={"/".join(map(str, k_)): int(v) for k_, v in inf.items()},
                max_gas_split_error=float(pd.DataFrame(out["gas"]).sum_check.abs().max()),
                max_E_split_error=float(rule.split_check.abs().max()), seconds=time.time() - t0)
    W.write_json(W.OUT / "crediting_meta.json", meta)
    print(f"  max KKT stationarity {meta['max_kkt']:.1e}, solver vs closed form: alpha "
          f"{meta['max_closed_form_diff']:.1e}, cost {meta['max_closed_form_cost_diff']:.1e}")
    print("crediting_error done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
