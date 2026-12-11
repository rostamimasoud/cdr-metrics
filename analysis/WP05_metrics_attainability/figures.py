"""WP5 figure (figures/), non-fossil methane, all measures deployed at t = 0.

  figW5_1_attainability  a: coverage (largest metric-m compensation within capacity / target)
                         against TH for CRF, dT and CT; neutrality is attainable above 1.
                         b-d: per-unit compensation of each store relative to a 1 kg CO2 pulse
                         removed permanently, b_{i,m}/Psi_m (= 1/D_{i,m}, storage-by-metric remark), against TH,
                         one panel per metric; negative = net warming at TH (dT only). Methane
                         removal (kg CH4, not comparable on this axis) is in the README table.
                         Layout: metric against horizon as AR6 Fig. 7.21.

Colours (palette check, light surface): metrics #0000ff #ff8c00 #800080, all pass; stores
in legend order #ff8c00 #0000ff #8b4513 #008000 #800080 (as WP4), all pass. Orange and ochre
are below 3:1 contrast, so both have a legend. No method notes inside the figure.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from common import COLOURS, DOUBLE, configure, panel_label  # noqa: E402  (upstream, read-only)

HERE = Path(__file__).resolve().parent
OUT, FIG = HERE / "results", HERE / "figures"
INK = "#2a2a2a"
METRIC_STYLE = {"CRF": ("#0000ff", "o", "Cumulative radiative forcing (CRF)"),
                "dT": ("#ff8c00", "s", "End-of-horizon temperature ($\\Delta T$)"),
                "CT": ("#800080", "^", "Cumulative temperature (CT)")}
STORE_STYLE = {"soil_carbon": ("#ff8c00", "o", "Soil carbon"), "biochar": ("#0000ff", "s", "Biochar"),
               "wood_products": ("#8b4513", "^", "Wood products"),
               "afforestation": ("#008000", "D", "Afforestation"),
               "beccs": ("#800080", "v", "BECCS (permanent)")}  # colour, marker (grey-scale print), label
TICKS = (20, 30, 50, 75, 100, 120, 150)


def main() -> int:
    configure()
    att = pd.read_csv(OUT / "attainability.csv")
    cr = pd.read_csv(OUT / "credits.csv")
    att, cr = att[att.ch4 == "non_fossil"], cr[cr.ch4 == "non_fossil"]
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 0.34 * DOUBLE))
    ax = axes[0]
    ax.axhline(1.0, color=INK, lw=0.6)
    for m, (c, mk, lab) in METRIC_STYLE.items():
        s = att[att.metric == m].sort_values("horizon_yr")
        ax.plot(s.horizon_yr, s.coverage, color=c, marker=mk, ms=2.8, lw=1.1, label=lab.split(" (")[-1].rstrip(")"))
    ax.set_ylabel("Coverage within capacity\n(available / target)")
    ax.set_ylim(0, None)
    ax.legend(loc="upper right", fontsize=5.6)
    for ax, m in zip(axes[1:], METRIC_STYLE):
        ax.axhline(0.0, color=INK, lw=0.6)
        ax.axhline(1.0, color=COLOURS["grid"], lw=0.8, ls=(0, (3, 2)))
        for name, (c, mk, lab) in STORE_STYLE.items():
            s = cr[(cr.metric == m) & (cr.measure == name)].sort_values("horizon_yr")
            ax.plot(s.horizon_yr, s.b_over_co2_pulse, color=c, marker=mk, ms=2.6, lw=1.1, label=lab)
        ax.set_ylim(-0.6, 1.1)
    axes[1].set_ylabel("Compensation per unit\n(relative to permanent removal)")
    for ax in axes[2:]:
        ax.set_yticklabels([])
    axes[3].legend(loc="lower left", fontsize=5.2)
    for ax, letter in zip(axes, "abcd"):
        ax.set_xlim(15, 155)
        ax.set_xticks(TICKS)
        ax.set_xticklabels([f"{t}" if t in (20, 50, 100, 150) else "" for t in TICKS])
        ax.set_xlabel("$T_H$ (yr)")
        ax.grid(True, color=COLOURS["grid"], lw=0.4)
        ax.set_axisbelow(True)
        panel_label(ax, letter, dx=-0.2, dy=1.12)
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "figW5_1_attainability.pdf")
    fig.savefig(FIG / "figW5_1_attainability.png", dpi=200)
    plt.close(fig)
    print("  figure -> figures/figW5_1_attainability.pdf")
    print("figures done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
