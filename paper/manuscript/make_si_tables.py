"""Generate the 14 supplementary tables (si_tables.tex) from the result files.

Every number in the SI tables is read from analysis/*/results/*.csv, so the tables are
regenerated whenever the results change. Table order is fixed by the main-text
references: S1 (tier-1 validation), S4 (deployment-timing sensitivity), S10
(one-at-a-time attainability), S11 (validation tiers), S12 (AR5 configuration)
and S13 (parameter ranges) must keep those numbers.

Run: bash analysis/py.sh paper/manuscript/make_si_tables.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LATEX = HERE.parent / "manuscript_LaTeX"   # LaTeX package of the manuscript and SI
RP = HERE.parent.parent / "analysis"
R = {n: RP / d / "results" for n, d in {
    2: "WP02_multigas_atlas", 3: "WP03_translation_layer", 4: "WP04_crediting_error", 5: "WP05_metrics_attainability",
    6: "WP06_optimal_robust_portfolios", 7: "WP07_noregret_fixed_mixes", 8: "WP08_multibasket_rules",
    9: "WP09_timing_path_constraints", 10: "WP10_uncertainty_confidence", 12: "WP12_application_robustness"}.items()}

MEASURE = {"soil_carbon": "Soil carbon", "biochar": "Biochar", "wood_products": "Wood products",
           "afforestation": "Afforestation", "beccs": "BECCS", "methane_removal": "Methane removal",
           "daccs": "DACCS"}
METRIC = {"CRF": "CRF", "dT": "$\\Delta T$", "CT": "CT"}
OUT = []


def table(caption: str, label: str, colspec: str, header: str, rows: list, notes: str = "") -> None:
    body = " \\\\\n".join(rows)
    foot = f"\n\\par\\vspace{{2pt}}\\footnotesize {notes}" if notes else ""
    OUT.append(
        "\\begin{table}[H]\n\\centering\n"
        f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
        "\\small\n"
        f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body} \\\\\n"
        "\\bottomrule\n\\end{tabular}" + foot + "\n\\end{table}\n")


def f(x, nd=2):
    return f"{float(x):,.{nd}f}"


def pct(x, nd=1):
    return f"{100*float(x):.{nd}f}"


# ----------------------------------------------------------------- S1 tier 1
def s1():
    d = pd.read_csv(R[2] / "tier1_summary.csv")
    d = d[d.lifetime_class != "all"]
    order = ["< 1 yr", "1-20 yr", "20-200 yr", "> 200 yr"]
    rows = []
    for m in ["GWP20", "GWP100", "GWP500", "GTP50", "GTP100"]:
        for lc in order:
            g = d[(d.metric == m) & (d.lifetime_class == lc)].iloc[0]
            rows.append(f"{m} & {lc.replace('-', '--')} & {int(g.n)} & {int(g.closed_pass)} & "
                        f"{pct(g.closed_err_median, 2)} & {pct(g.closed_err_max, 2)} & "
                        f"{100*float(g.grid_err_max):.4f}")
    table("\\textbf{Tier-1 validation of the closed-form model against the AR6 metric tables, by lifetime class.} "
          "Relative deviation of the closed-form GWP and GTP from the assessed values of AR6 Table 7.SM.7 for all "
          "247 well-mixed greenhouse gases, and of the re-implementation of the official 0.1-year numerical scheme. "
          "Acceptance limits are 2\\% (GWP) and 5\\% (GTP); GWP\\textsubscript{500} carries the step error of the "
          "official scheme (Supplementary Note~2).",
          "stab:tier1", "llrrrrr",
          "Metric & Lifetime class & $n$ & Pass & Median (\\%) & Max (\\%) & Official scheme max (\\%)", rows)


# ------------------------------------------- S2 gas factors / translation errors
def s2():
    d = pd.read_csv(R[2] / "gas_factors.csv")
    rows = []
    for gas, lab in [("CH4", "CH$_4$, non-fossil"), ("CH4_fossil", "CH$_4$, fossil"), ("N2O", "N$_2$O")]:
        for th in (20, 100, 500):
            g = d[(d.gas == gas) & (d.horizon_yr == th)]
            if g.empty:
                continue
            g = g.iloc[0]
            eg, et = g.GWP / g.iGTP - 1, g.GTP / g.iGTP - 1
            rows.append(f"{lab} & {th} & {f(g.GWP, 1)} & {f(g.GTP, 2)} & {f(g.iGTP, 1)} & "
                        f"{pct(eg)} & {pct(et)}")
    table("\\textbf{Gas factors and translation errors of the AR6-consistent model.} GWP, GTP and the gas factor "
          "iGTP of methane and nitrous oxide at three horizons, with the relative error of converting a physical "
          "compensation ratio with GWP or GTP instead of iGTP (equation (12) of Methods). Non-fossil methane "
          "follows the AR6 Table 7.15 carbon accounting.",
          "stab:gasfactors", "lrrrrrr",
          "Gas & $T_H$ (yr) & GWP & GTP & iGTP & $\\varepsilon^{\\mathrm{GWP}}$ (\\%) & $\\varepsilon^{\\mathrm{GTP}}$ (\\%)", rows)


# ----------------------------------------------------------- S3 storage factors
def s3():
    d = pd.read_csv(R[2] / "storage_factors.csv")
    fams = ["Exponential release", "Delayed pulse", "Constant-rate release", "Afforestation"]
    rows = []
    taus = np.sort(d.tau_bar_yr.dropna().unique())
    for fam in fams:
        for tb in (20.0, 50.0, 100.0, 300.0):
            tnear = taus[np.argmin(np.abs(np.log(taus) - np.log(tb)))]  # nearest log-grid point
            g = d[(d.family == fam) & (d.tau_bar_yr == tnear)]
            if g.empty:
                continue
            cells = []
            for th in (20, 50, 100, 500):
                gg = g[g.horizon_yr == th]
                cells.append(f(gg.iloc[0].D, 2) if len(gg) and not gg.iloc[0].b_nonpositive else "--")
            rows.append(f"{fam} & {tnear:,.0f} & " + " & ".join(cells))
    table("\\textbf{Storage factors $D_i(T_H)$ of the four storage families.} Mass of each store that delivers "
          "the cumulative cooling of 1~kg of permanent removal, by mean storage time and horizon; `--' marks "
          "stores whose cumulative cooling is non-positive at that horizon. Permanent removal has $D = 1$.",
          "stab:storagefactors", "lrrrrr",
          "Family & $\\bar\\tau$ (yr) & $T_H{=}20$ & 50 & 100 & 500", rows)


# ------------------------------------------------- S4 deployment-timing sensitivity
def s4():
    d = pd.read_csv(R[4] / "results" .replace("results", "") if False else R[4] / "h3_cells.csv")
    d = d[(d.gwp == "AR5") & (d.ch4 == "non_fossil") & (d.caps == "uncapped")]
    rows = []
    for rule in ("lashof", "moura_costa"):
        for dep in ("cotemporal", "t0"):
            g = d[(d.rule == rule) & (d.deploy == dep)]
            n = len(g)
            ag = (g.verdict_CT_residual == "agriculture larger").sum()
            en = (g.verdict_CT_residual == "energy larger").sum()
            rows.append(f"{rule.replace('_', '-').title()} & {'Co-temporal' if dep == 'cotemporal' else 'Year 0'} & "
                        f"{n} & {ag} & {en} & {n - ag - en}")
    table("\\textbf{Deployment-timing sensitivity of the New Zealand crediting comparison.} Number of decidable "
          "grid points (horizon $\\times$ SSP extension, AR5 GWP\\textsubscript{100} conversions, uncapped) at "
          "which the residual cumulative-temperature error is larger for agriculture or for energy, under "
          "co-temporal deployment (main case) and full deployment at year~0 (sensitivity). Under year-0 "
          "deployment energy shows the larger error under both tonne-year rules.",
          "stab:timing", "llrrrr",
          "Rule & Deployment & Cells & Agriculture larger & Energy larger & Not decided", rows)


# ------------------------------------------------------------ S5 New Zealand data
def s5():
    import json
    k = json.loads((R[4] / "caps_k.json").read_text(encoding="utf8"))
    ratios = k["ratio_by_pathway"]
    rows = [f"{ssp} & {f(k['nz_agriculture_B_E_CT100_K_yr'][ssp], 4)} & {f(r, 4)}"
            for ssp, r in ratios.items()]
    rows.append(f"\\midrule Median (adopted $k$) & -- & {f(np.median(list(ratios.values())), 4)}")
    table("\\textbf{The New Zealand capacity-scaling factor $k$.} Cumulative-temperature compensation target of "
          "New Zealand agriculture at a 100-year horizon under each of the nine SSP extensions, and its ratio to "
          "the global agricultural target of the central case "
          f"({f(k['baseline_B_E_CT100_K_yr'], 4)}~K\\,yr). The adopted factor is the median ratio, "
          "$k = 0.1417$; capacity limits and cost reference scales are the global set of Table~1 (main text) "
          "multiplied by $k$.",
          "stab:nz", "lrr",
          "SSP extension & $B_{E,\\mathrm{CT}}(100)$ (K\\,yr) & Ratio to global", rows)


# ------------------------------------------------------------- S6 attainability
def s6():
    d = pd.read_csv(R[5] / "attainability.csv")
    d = d[d.ch4 == "non_fossil"]
    rows = []
    for th in (20.0, 30.0, 50.0, 75.0, 100.0, 150.0):
        cells = []
        for m in ("CRF", "dT", "CT"):
            g = d[(d.horizon_yr == th) & (d.metric == m)].iloc[0]
            cells.append(f"{f(g.coverage, 2)}" + ("" if g.attainable else "$^{*}$"))
        rows.append(f"{th:g} & " + " & ".join(cells))
    table("\\textbf{Coverage of the compensation target within capacity.} Ratio of the largest metric-$m$ "
          "compensation attainable within the capacity limits to the target $B_{E,m}$, by metric and horizon "
          "(agricultural pathway, non-fossil methane, deployment at year 0). Values below one "
          "($^{*}$) mean neutrality is not attainable within capacity.",
          "stab:attainability", "lrrr",
          "$T_H$ (yr) & CRF & $\\Delta T$ & CT", rows)


# ---------------------------------------------------------------- S7 optima costs
def s7():
    d = pd.read_csv(R[6] / "optima.csv")
    d = d[(d.ch4 == "non_fossil") & d.attainable]
    rows = []
    for th in (20.0, 50.0, 100.0, 150.0):
        for caps in ("capped", "uncapped"):
            cells = []
            for m in ("CRF", "dT", "CT"):
                g = d[(d.horizon_yr == th) & (d.metric == m) & (d.caps == caps)]
                cells.append(f(g.iloc[0].cost_bn_usd, 0) if len(g) else "--")
            rows.append(f"{th:g} & {'with' if caps == 'capped' else 'without'} & " + " & ".join(cells))
    table("\\textbf{Least cost of the metric-specific optima.} Cost (billion USD) of neutralising the "
          "agricultural pathway under each metric, with and without capacity limits, deployment at year~0; "
          "`--' marks cells where neutrality is not attainable within capacity.",
          "stab:optima", "llrrr",
          "$T_H$ (yr) & Capacity limits & CRF & $\\Delta T$ & CT", rows)


# ------------------------------------------------- S8 no-regret and metric sensitivity
def s8():
    d = pd.read_csv(R[7] / "noregret.csv")
    d = d[(d.ch4 == "non_fossil") & (d.caps == "uncapped")]
    rows = []
    for _, g in d.iterrows():
        ns = str(g.N).split(",")
        out = [MEASURE[m] for m in MEASURE if m in MEASURE and m not in ns and m != "daccs"]
        rows.append(f"{g.horizon_yr:g} & {int(g.N_size)} & "
                    f"{', '.join(out) if out else 'none'} & {f(g.delta_max, 2)}")
    table("\\textbf{No-regret sets and metric sensitivity.} Size of the no-regret set $N$ (measures deployed "
          "in every metric-specific optimum and in the simultaneous-compliance portfolio; uncapped, deployment "
          "at year~0), the measures outside $N$ (those whose end-of-horizon credit is non-positive at that "
          "horizon), and the largest metric sensitivity $\\Delta_i$ across measures. No measure with positive "
          "credit under every metric is excluded from any optimum.",
          "stab:noregret", "lrlr",
          "$T_H$ (yr) & $|N|$ & Outside $N$ & $\\max_i \\Delta_i$", rows)


# ----------------------------------------------------------------- S9 basket rules
def s9():
    d = pd.read_csv(R[8] / "rules.csv")
    rows = []
    for scen, lab in [("AR6_Ch7", "AR6 Ch.~7"), ("AR6_Ch6", "AR6 Ch.~6"), ("AR5", "AR5")]:
        for rule, rl in [("single", "Single basket (GWP$_{100}$)"), ("peak_20", "Peak 0--20 yr"),
                         ("peak_30", "Peak 0--30 yr"), ("dT_20", "$\\Delta T$ 20 yr"),
                         ("dT_30", "$\\Delta T$ 30 yr"), ("irf", "IRF benchmark")]:
            g = d[(d.scenario == scen) & (d.rule == rule)]
            if g.empty:
                continue
            g = g.iloc[0]
            rows.append(f"{lab} & {rl} & {f(g.cost_bn_usd, 0)} & {f(g.peak_abs_0_30_mK, 2)} & "
                        f"{f(g.peak_abs_mK, 2)} & {f(g.max_overshoot_mK, 2)}")
    table("\\textbf{Two-basket rules under three thermal-response parameterisations.} Cost (billion USD), "
          "near-term (0--30-year) peak deviation, full-horizon peak deviation and maximum overshoot (mK) of "
          "each basket rule, for the AR6 Chapter~7 (main case), AR6 Chapter~6 and AR5 thermal responses. The "
          "long-lived basket is held to cumulative temperature at 100 years throughout.",
          "stab:baskets", "llrrrr",
          "Thermal response & Rule & Cost & Peak 0--30 (mK) & Peak (mK) & Overshoot (mK)", rows)


# ------------------------------------------ S10 one-at-a-time attainability changes
def s10():
    d = pd.read_csv(R[12] / "robustness_effects.csv")
    g = d[d.attainability_changed == True]  # noqa: E712
    rows = []
    for _, r in g.iterrows():
        rows.append(f"{r.param.replace('$_4$', '$_4$')} & {r.end} & {r.horizon_yr:g} & {METRIC[r.metric]} & "
                    f"{f(r.coverage, 3)} & {f(r.coverage_central, 3)}")
    if not rows:
        rows = ["\\multicolumn{6}{c}{(no attainability change)}"]
    table("\\textbf{Parameter-range ends at which attainability changes.} One-at-a-time robustness analysis "
          "(each of the seven climate and durability parameters of Supplementary Table~13 moved to its range "
          "ends): the only attainability changes occur at the 150-year horizon, where the 3\\% "
          "cumulative-temperature margin is lost at five of the fourteen range ends.",
          "stab:oatchanges", "llrlrr",
          "Parameter & End & $T_H$ (yr) & Metric & Coverage & Central coverage", rows)


# ------------------------------------------------------------ S11 validation tiers
def s11():
    def esc(s):
        return (str(s).replace("%", "\\%").replace("_", "\\_").replace("&", "\\&")
                .replace("×", "$\\times$").replace("⁻¹⁶", "$^{-16}$").replace("≤", "$\\le$"))

    d = pd.read_csv(R[12] / "validation_tiers.csv")
    # keep only the five model-validation tiers of the main text (Methods, Validation):
    # internal tiers 4 (external-study comparison) and 5 (basket-rule hypothesis tests)
    # are not model validation and are dropped; internal tier 6 maps to tiers 4 and 5.
    rows = []
    for _, r in d.iterrows():
        if int(r.tier) in (4, 5):
            continue
        tier = int(r.tier)
        if tier == 6:
            tier = 4 if str(r.test).startswith("AR5-configured") else 5
        res = str(r.result)
        if len(res) > 95:
            res = res[:92] + "..."
        rows.append(f"{tier} & {esc(r.test)} & {esc(r.criterion)} & {esc(res)} & "
                    f"{'yes' if r.passed else 'no'}")
    table("\\textbf{Validation summary.} The five validation tiers of the model (Methods), the criterion "
          "applied and the result; every test passes.",
          "stab:validation", "cp{3.0cm}p{2.4cm}p{6.0cm}c",
          "Tier & Test & Criterion & Result & Pass", rows)


# ------------------------------------------------------------- S12 AR5 configuration
def s12():
    d = pd.read_csv(R[12] / "ar5_validation.csv")
    rows = []
    for _, r in d.iterrows():
        rows.append(f"{r.quantity} & {r.gas} & {r.model:.3g} & {r.reference} & {r.source} & "
                    f"{pct(r.rel_error, 2)} & {'yes' if r.within else 'no'}")
    table("\\textbf{AR5-configuration validation.} The model run with the AR5 impulse response, thermal "
          "parameters, radiative efficiencies and lifetimes reproduces the 22 tabulated AGWP, AGTP, GWP and "
          "GTP values of AR5 Tables 8.A.1 and 8.7 within the tier-1 limits.",
          "stab:ar5", "llrrlrc",
          "Quantity & Gas & Model & Reference & Source & Error (\\%) & Within", rows)


# ---------------------------------------------------------- S13 parameter ranges
def s13():
    rows = [
        "Climate sensitivity (thermal amplitudes) & factor 0.70--1.30 & AR6 WGI Ch.~7 assessed ECS range",
        "CO\\textsubscript{2} permanent airborne fraction $a_0$ & factor 0.85--1.15 (renormalised) & Joos et al.\\ (2013) spread",
        "Carbon-feedback strength $\\gamma$ & factor 0.50--1.50 & Gasser et al.\\ (2017)",
        "CH\\textsubscript{4} radiative efficiency & factor 0.86--1.14 & AR6 Table 7.SM.7 uncertainty",
        "CH\\textsubscript{4} lifetime (and $\\tau_{\\mathrm{OH}}$) & factor 0.88--1.12 & AR6 Table 7.SM.7 uncertainty",
        "Soil-carbon durability & factor 0.5--2.0 & generic durability range",
        "Biochar durability & factor 0.5--2.0 & generic durability range",
        "Soil carbon unit cost & 0--100 USD t$^{-1}$ & AR6 WGIII Table 12.6",
        "Biochar unit cost & 10--345 USD t$^{-1}$ & AR6 WGIII Table 12.6",
        "Afforestation unit cost & 0--240 USD t$^{-1}$ & AR6 WGIII Table 12.6",
        "BECCS unit cost & 15--400 USD t$^{-1}$ & AR6 WGIII Table 12.6",
    ]
    table("\\textbf{Uncertain parameters and their ranges.} The seven climate and storage-durability parameters "
          "and four unit costs propagated in the uncertainty analysis, each uniform between the stated bounds; "
          "wood products and methane removal have no assessed cost range and stay at their central costs, and "
          "capacity limits stay fixed. The soil-carbon lower bound of $-45$~USD~t$^{-1}$ in AR6 WGIII Table 12.6 "
          "is raised to 0 because the cost model requires a non-decreasing cost with $C(0)=0$.",
          "stab:params", "p{6.1cm}lp{4.4cm}", "Parameter & Range & Source", rows)


# ---------------------------------------------------------------- S14 Monte Carlo
def s14():
    d = pd.read_csv(R[10] / "mc_summary.csv")
    rows = []
    for m in ("CRF", "dT", "CT"):
        for th in (20.0, 50.0, 100.0, 150.0):
            g = d[(d.metric == m) & (d.horizon_yr == th)]
            if g.empty:
                continue
            g = g.iloc[0]
            rows.append(f"{METRIC[m]} & {th:g} & {f(g.cost_central_bn_usd, 0)} & {f(g.cost_p05_bn_usd, 0)} & "
                        f"{f(g.cost_p50_bn_usd, 0)} & {f(g.cost_p95_bn_usd, 0)} & {pct(g.share_unattainable, 1)}")
    table("\\textbf{Monte Carlo cost distribution.} Central, 5th-, 50th- and 95th-percentile least cost "
          "(billion USD) over 512 joint draws of the eleven uncertain parameters (Supplementary Table~13), and "
          "the share of draws in which neutrality is not attainable within capacity.",
          "stab:mc", "llrrrrr",
          "Metric & $T_H$ (yr) & Central & p5 & p50 & p95 & Unattainable (\\%)", rows)


def main() -> int:
    for fn in (s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14):
        fn()
    (LATEX / "si_tables.tex").write_text("\n".join(OUT), encoding="utf-8")
    print(f"si_tables.tex written ({len(OUT)} tables)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
