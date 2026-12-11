"""Baseline rerun: every upstream script with the AR6-consistent model.

No upstream file is edited. Before the scripts are imported this runner
  * replaces cipo.AR6 / cipo.climate.AR6 by rpwork.AR6M with the chosen
    methane convention (scripts bind the name with `from cipo import AR6`);
  * corrects AR6_REFERENCE in place: the two AGWP_CO2 entries hold AR5 values
    (9.17e-14, 2.49e-14) although labelled AR6 Table 7.SM.7 (8.95e-14, 2.43e-14);
  * routes direct methane removal to the gas-only response (scenarios
    builders replaced by rpwork.models versions);
and after import redirects common.TAB_DIR/DATA_DIR (and the SI-table writer)
to analysis/WP01_corrected_baseline/results/<ch4>/, and common.FIG_DIR to figures/ for the main
case (non-fossil) or to a scratch folder for the gas-only case.

Special case: under the non-fossil convention the cumulative effect of a CH4
pulse has no finite limit (the net -0.69 kg CO2 sink is permanent), so
fig1 panel d, which normalises by that limit, is drawn with the gas-only
model. Recorded in run_log.json.

Two figure corrections (2026-11-17), also at run time:
  * fig3 panel c draws the least-cost mix at six horizons without checking the
    solve. At 200, 300 and 500 yr the target is not attainable within the
    capacity limits (coverage < 1): the solve fails, returns every measure at
    its cap, and upstream draws that as a mix. Those bars are drawn faded and
    hatched, with a legend entry; the table is unchanged (success = False).
  * fig4 panel d labels its light bars 'Neutral in expectation', but upstream
    computes them with robust_portfolio(confidence=0.5), whose Cantelli
    multiplier is kappa = sqrt(0.5/0.5) = 1, a one-standard-deviation margin
    (a distribution-free 50 % guarantee). They are recomputed with kappa = 0
    (mean cooling >= mean warming), which is what the label states. Panel c
    and table4b are unchanged; their premium is relative to the 50 % guarantee.
  Both are recorded in results/<ch4>/figure_corrections.json.

Usage (one process per environment group, see run_d1b.sh):
  py.sh run_d1b.py --ch4 non_fossil --stages validation,fig1_framework --fresh
"""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import cipo
import cipo.climate
import numpy as np
from matplotlib.patches import Patch

from rpwork import models, solvers
from rpwork.climate import AR6_AGWP_CO2, AR6M

HERE = Path(__file__).resolve().parent
ALL_STAGES = ["validation", "fig1_framework", "fig2_durability", "fig3_portfolio",
              "fig4_uncertainty", "fig5_dynamic", "si_figures", "sobol_convergence",
              "fig6_atlas", "make_si_tables"]


def factory(ch4):
    def AR6(feedback: bool = True):  # same signature as cipo.AR6
        return AR6M(feedback=feedback, ch4=ch4)
    AR6.__doc__ = f"rpwork.AR6M(ch4={ch4!r}) injected by run_d1b"
    return AR6


def install_figure_corrections(mod, stage: str) -> dict:
    """The two figure corrections of the module docstring. Returns the record
    that build() fills in (empty for every other stage)."""
    rec: dict = {}
    if stage == "fig3_portfolio":
        orig_save = mod.save

        def save(fig, name):
            if name == "fig3_portfolio":
                cm, pathway = mod.AR6(), mod.agriculture_pathway()
                cov = [float(mod.Portfolio(cm, mod.agriculture_measures(convex=True), pathway,
                                           horizon=th).attainability()["coverage"])
                       for th in mod.HORIZONS]
                bad = [k for k, c in enumerate(cov) if c < 1.0]
                ax = next(a for a in fig.axes if a.get_xlabel() == "Policy time horizon (yr)")
                for cont in ax.containers:
                    for k in bad:
                        cont.patches[k].set_alpha(0.35)
                        cont.patches[k].set_hatch("////")
                        cont.patches[k].set_edgecolor("white")
                ax.set_ylim(0, 1.16)
                ax.set_yticks(np.linspace(0.0, 1.0, 6))
                first = ax.get_legend()               # the measure legend below the panel
                ax.add_artist(first)
                first.set_clip_on(False)              # add_artist clips to the axes patch
                proxy = Patch(facecolor="#9e9e9e", alpha=0.35, hatch="////", edgecolor="white",
                              label="Not attainable within capacity")
                ax.legend(handles=[proxy], loc="upper right", frameon=False, fontsize=5.6,
                          handlelength=1.4, borderaxespad=0.1)
                rec.update(horizons_yr=list(mod.HORIZONS), coverage_at_caps=cov,
                           marked_not_attainable_yr=[mod.HORIZONS[k] for k in bad])
            return orig_save(fig, name)

        mod.save = save
    elif stage == "fig4_uncertainty":
        orig_rp = mod.robust_portfolio
        calls: list = []

        def robust_portfolio(base, mean_b, cov_b, target_warming, warming_variance=0.0,
                             confidence=0.9):
            out = orig_rp(base, mean_b, cov_b, target_warming, warming_variance, confidence)
            calls.append(float(confidence))
            if len(calls) == 1:                       # rob: the guaranteed portfolio of panel d
                rec.update(confidence_shown=float(confidence), cost_shown_trillion=out["cost"] / 1e12)
            elif len(calls) == 2:                     # exp_alpha: 'Neutral in expectation'
                if confidence != 0.5:
                    raise RuntimeError(f"fig4 correction: unexpected call sequence {calls}")
                ms = list(base.interventions)
                sol = solvers.min_cost(ms, [(np.asarray(mean_b, float), float(target_warming))],
                                       upper=solvers.caps_of(ms))
                e0 = float(np.asarray(mean_b, float) @ sol.alpha)
                c0, c50, cs = sol.cost / 1e12, out["cost"] / 1e12, rec["cost_shown_trillion"]
                rec.update(
                    upstream_kappa_at_50pct=out["kappa"],
                    cost_50pct_trillion=c50,
                    cost_expectation_trillion=c0,
                    cost_expectation_upstream_cost_fn_trillion=float(base.cost(sol.alpha)) / 1e12,
                    expected_cooling_minus_target=e0 - float(target_warming),
                    alpha_expectation_Gt=[float(a) / 1e12 for a in sol.alpha],
                    alpha_50pct_Gt=[float(a) / 1e12 for a in out["alpha"]],
                    premium_shown_vs_50pct_pct=100.0 * (cs / c50 - 1.0),
                    premium_shown_vs_expectation_pct=100.0 * (cs / c0 - 1.0),
                    premium_50pct_vs_expectation_pct=100.0 * (c50 / c0 - 1.0),
                )
                out = dict(out, alpha=sol.alpha, cost=sol.cost, kappa=0.0, success=sol.success)
            else:
                raise RuntimeError(f"fig4 correction: unexpected call sequence {calls}")
            return out

        mod.robust_portfolio = robust_portfolio
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ch4", choices=["non_fossil", "gas_only"], required=True)
    ap.add_argument("--stages", default=",".join(ALL_STAGES))
    ap.add_argument("--fresh", action="store_true", help="empty the output folder first")
    args = ap.parse_args()

    out = HERE / "results" / args.ch4
    # Figures: the main case (non-fossil) goes to figures/ (one figure folder, as in
    # WP02/WP03). The gas-only figures are a sensitivity duplicate of the same
    # 11 plots; their numbers are in the tables and in results/headline_compare.csv,
    # so they are drawn into a scratch folder that run_wp1.sh deletes afterwards.
    fig = HERE / "figures" if args.ch4 == "non_fossil" else out / "_figures_scratch"
    if args.fresh:
        for d in (out, fig):
            if d.exists():
                shutil.rmtree(d)
    for d in (out / "tables", out / "si_tables", fig):
        d.mkdir(parents=True, exist_ok=True)

    main_ar6 = factory(args.ch4)
    cipo.AR6 = main_ar6
    cipo.climate.AR6 = main_ar6
    ref = cipo.climate.AR6_REFERENCE
    ref["AGWP_CO2_20"], ref["AGWP_CO2_100"] = AR6_AGWP_CO2[20], AR6_AGWP_CO2[100]

    import scenarios
    scenarios.agriculture_measures = models.agriculture_measures
    scenarios.net_zero_measures = models.net_zero_measures

    import common
    common.FIG_DIR, common.TAB_DIR, common.DATA_DIR = str(fig), str(out / "tables"), str(out)

    log_path = out / "run_log.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
    status = 0
    for stage in [s for s in args.stages.split(",") if s]:
        mod = importlib.import_module(stage)
        note = ""
        if hasattr(mod, "AR6"):
            mod.AR6 = main_ar6
            if stage == "fig1_framework" and args.ch4 == "non_fossil":
                mod.AR6 = factory("gas_only")
                note = "fig1 drawn with gas-only CH4: non-fossil CH4 has no finite iAGTP limit"
        for name in ("agriculture_measures", "net_zero_measures"):
            if hasattr(mod, name):
                setattr(mod, name, getattr(models, name))
        if stage == "make_si_tables":
            mod.TAB_DIR, mod.OUT = str(out / "tables"), str(out / "si_tables")
        corr = install_figure_corrections(mod, stage)
        if stage in ("fig3_portfolio", "fig4_uncertainty"):
            note = "figure correction applied, see figure_corrections.json"
        t0 = time.time()
        rec = {"stage": stage, "ch4": args.ch4, "python": sys.version.split()[0], "note": note}
        try:
            mod.build()
            if stage in ("fig3_portfolio", "fig4_uncertainty"):
                if not corr:
                    raise RuntimeError(f"{stage}: figure correction did not run")
                cpath = out / "figure_corrections.json"
                allc = json.loads(cpath.read_text(encoding="utf-8")) if cpath.exists() else {}
                allc[stage] = corr
                cpath.write_text(json.dumps(allc, indent=2, ensure_ascii=False), encoding="utf-8")
            rec["status"] = "ok"
        except Exception:  # record and continue with the other stages
            rec["status"] = "error"
            rec["traceback"] = traceback.format_exc()
            status = 1
        rec["seconds"] = round(time.time() - t0, 1)
        log.append(rec)
        log_path.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({k: v for k, v in rec.items() if k != "traceback"}, ensure_ascii=False), flush=True)
        if rec["status"] == "error":
            print(rec["traceback"], flush=True)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
