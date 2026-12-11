"""Fig. 1 of the manuscript: the study framework.

a  Agricultural pathway to be offset (the agricultural Scenario A of the upstream scripts, scenarios.agriculture_pathway): CH4 and N2O.
b  Carbon stored by the five CO2 stores per unit of peak storage, from the closed-form flux profiles of
   the upstream intervention families with the Scenario A parameters
   (scenarios.agriculture_measures: soil carbon tau 25 yr, biochar tau 350 yr, wood products fixed term
   55 yr, afforestation tau_g 28 yr / tau_d 160 yr, BECCS permanent). Methane removal stores no carbon
   (it removes CH4 itself), so it has no curve here.
c  The three metrics of the pathway at T_H = 100 yr with the corrected model (rpwork AR6M, non-fossil
   CH4): radiative forcing integrated to T_H (CRF), temperature at T_H (dT), temperature integrated to
   T_H (CT); same functions as rpwork.metrics.target.
d  The questions of the paper, in the order of the Results sections.
Layout: pathway / intervention profiles / climate response; styles from
WP1/upstream/scripts/common.py. Run: bash analysis/py.sh paper/figures/make_fig_framework.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

from common import COLOURS, DOUBLE, configure, panel_label  # noqa: E402  (upstream, read-only)
import scenarios as sc  # noqa: E402  (upstream, read-only)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "analysis"))
from rpwork import metrics as Mt  # noqa: E402
from rpwork import models as M  # noqa: E402

INK, MUTED = "#2a2a2a", "#7a7a7a"
STORE = [("Soil carbon", "#ff8c00"), ("Biochar", "#0000ff"), ("Wood products", "#8b4513"),
         ("Afforestation", "#008000"), ("BECCS", "#800080")]
METRIC_C = {"CRF": "#0000ff", "dT": "#ff8c00", "CT": "#800080"}
TH = 100.0


def stored(name: str, t: np.ndarray) -> np.ndarray:
    """Carbon held by a store per unit of peak storage (closed forms of the upstream intervention families)."""
    if name == "Soil carbon":
        return np.exp(-t / 25.0)
    if name == "Biochar":
        return np.exp(-t / 350.0)
    if name == "Wood products":
        return np.where(t < 55.0, 1.0, 0.0)
    if name == "Afforestation":
        tg, td = 28.0, 160.0
        a = (1.0 - np.exp(-t / tg)) * np.exp(-t / td)
        return a / a.max()
    return np.ones_like(t)  # BECCS


def main() -> int:
    configure()
    case = M.agriculture_case(ch4="non_fossil")
    cm, path = case.model, case.pathway
    t = np.linspace(0.0, 200.0, 2001)

    fig = plt.figure(figsize=(DOUBLE, 0.62 * DOUBLE))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 0.78], hspace=0.55, wspace=0.42,
                          left=0.07, right=0.985, top=0.95, bottom=0.03)

    # a: emission pathway
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    te = np.linspace(0.0, 199.9, 2000)  # the pathway signal ends at year 200
    ch4 = path.emissions["CH4"].eval(te) / sc.MT
    n2o = path.emissions["N2O"].eval(te) / sc.MT
    ax1.plot(te, ch4, color=INK, lw=1.3)
    ax2.plot(te, n2o, color=INK, lw=1.3)
    ax1.set_ylim(0, 9.0)
    ax2.set_ylim(0, 0.34)
    ax1.set_ylabel("CH$_4$ (Mt yr$^{-1}$)")
    ax2.set_ylabel("N$_2$O (Mt yr$^{-1}$)")
    ax2.set_xlabel("Year from present")
    plt.setp(ax1.get_xticklabels(), visible=False)
    for ax in (ax1, ax2):
        ax.set_xlim(0, 200)
        ax.axvspan(20, 150, color=COLOURS["grid"], alpha=0.45, lw=0, zorder=0)
    ax1.text(85, 1.2, "Horizons $T_H$ 20–150 yr", ha="center", fontsize=6.2, color=MUTED)
    panel_label(ax1, "a", dx=-0.30, dy=1.12)

    # b: storage profiles
    axb = fig.add_subplot(gs[0:2, 1])
    for name, c in STORE:
        y = stored(name, t)
        if name == "Wood products":  # drawn above the BECCS line it shares until year 55
            axb.plot([0, 55, 55, 200], [1, 1, 0, 0], color=c, lw=1.6, label=name, zorder=4)
        else:
            axb.plot(t, y, color=c, lw=1.3, label=name, ls=(0, (4, 2)) if name == "BECCS" else "-",
                     zorder=3)
    axb.set_xlim(0, 200)
    axb.set_ylim(0, 1.08)
    axb.set_xlabel("Year after deployment")
    axb.set_ylabel("Carbon stored (fraction of peak)")
    axb.legend(loc="lower left", bbox_to_anchor=(0.40, 0.06), fontsize=6.0)
    panel_label(axb, "b", dx=-0.20, dy=1.06)

    # c: the three metrics of the pathway at T_H
    rf = Mt.pathway_rf(cm, path)
    dte = path.response(cm)
    F = rf.eval(t) * 1e3
    T = dte.eval(t) * 1e3
    axc1 = fig.add_subplot(gs[0, 2])
    axc2 = fig.add_subplot(gs[1, 2], sharex=axc1)
    m = t <= TH
    axc1.plot(t, F, color=INK, lw=1.1)
    axc1.fill_between(t[m], 0, F[m], color=METRIC_C["CRF"], alpha=0.35, lw=0)
    axc1.text(0.45 * TH, 0.45 * F[m].max(), "CRF", color=METRIC_C["CRF"], ha="center", fontsize=7,
              fontweight="bold")
    axc2.plot(t, T, color=INK, lw=1.1)
    axc2.fill_between(t[m], 0, T[m], color=METRIC_C["CT"], alpha=0.35, lw=0)
    axc2.text(0.45 * TH, 0.45 * T[m].max(), "CT", color=METRIC_C["CT"], ha="center", fontsize=7,
              fontweight="bold")
    tH = float(dte.eval(TH)) * 1e3
    axc2.plot([TH], [tH], "o", color=METRIC_C["dT"], ms=4.5, zorder=5)
    axc2.annotate("$\\Delta T$", (TH, tH), xytext=(8, -2), textcoords="offset points", color=METRIC_C["dT"],
                  fontsize=7, fontweight="bold", va="top")
    for ax in (axc1, axc2):
        ax.axvline(TH, color=MUTED, lw=0.6, ls=":")
        ax.set_xlim(0, 200)
        ax.set_ylim(0, None)
    axc1.set_ylabel("Forcing (mW m$^{-2}$)")
    axc2.set_ylabel("Warming (mK)")
    axc2.set_xlabel("Year from present")
    axc2.set_xticks([0, 50, 100, 150, 200])
    axc2.set_xticklabels(["0", "50", "$T_H$", "150", "200"])
    plt.setp(axc1.get_xticklabels(), visible=False)
    panel_label(axc1, "c", dx=-0.26, dy=1.12)

    # d: questions of the paper
    axd = fig.add_subplot(gs[2, :])
    axd.set_axis_off()
    axd.set_xlim(0, 6)
    axd.set_ylim(0, 1)
    boxes = ["Compensation ratio\n= gas factor\n× storage factor",
             "Targets, attainability\nand least-cost\nportfolios",
             "Cost of metric\nambiguity and\ndeployment timing",
             "Two-basket\nrules",
             "Guaranteed\nneutrality under\nuncertainty",
             "Current crediting\nin New Zealand"]
    for k, txt in enumerate(boxes):
        x0 = k + 0.06
        # plain flowchart: rectangular white boxes, thin ink border, simple arrows
        axd.add_patch(Rectangle((x0, 0.12), 0.84, 0.76, fc="white", ec=INK, lw=0.7))
        axd.text(x0 + 0.42, 0.50, txt, ha="center", va="center", fontsize=6.0, color=INK, linespacing=1.25)
        if k < 5:
            axd.add_patch(FancyArrowPatch((x0 + 0.85, 0.50), (x0 + 1.05, 0.50), arrowstyle="-|>",
                                          mutation_scale=7, lw=0.7, color=INK))
    panel_label(axd, "d", dx=-0.02, dy=1.10)

    HERE.mkdir(exist_ok=True)
    fig.savefig(HERE / "Fig_framework.pdf")
    fig.savefig(HERE / "Fig_framework.png", dpi=220)
    plt.close(fig)
    print("wrote Fig_framework.pdf/.png", "dT(TH) mK", round(tH, 3), "max F mW", round(F[m].max(), 2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
