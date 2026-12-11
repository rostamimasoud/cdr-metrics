"""WP12 figure.

figW12_1_robustness  one-at-a-time robustness of the least cost: for each
                     metric (columns) and TH = 50 and 100 yr (rows), the relative change of the least
                     cost when one of the seven uncertainty parameters is moved to the low (light bar) or
                     high (dark bar) end of its range. Same reporting rule as the central case (
                     capped optimum where attainable, otherwise uncapped; at 50 and 100 yr no
                     parameter end changes attainability, robustness_meta.json). Layout: tornado
                     diagram, the usual display of one-at-a-time sensitivity; bars per parameter as
                     WP10 figW10_2, same parameter names and colours. Parameters
                     ordered by their swing in the cumulative-temperature 100-yr panel, the same order
                     in every panel.
Other WP12 results are tables.
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import wp12 as W  # noqa: E402
from common import COLOURS, DOUBLE, configure, panel_label  # noqa: E402  (upstream, read-only)

TITLES = {"CRF": "Cumulative radiative forcing", "dT": "End-of-horizon temperature",
          "CT": "Cumulative temperature"}
ROWS = (50.0, 100.0)


def save(fig, name):
    W.FIG.mkdir(exist_ok=True)
    fig.savefig(W.FIG / f"{name}.pdf")
    fig.savefig(W.FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"  figure -> figures/{name}.pdf")


def fig_robustness():
    ef = pd.read_csv(W.OUT / "robustness_effects.csv")
    assert not ef[ef.horizon_yr.isin(ROWS)].attainability_changed.any()
    ref = ef[(ef.metric == "CT") & (ef.horizon_yr == 100.0)]
    swing = ref.groupby("param").cost_rel_change.agg(lambda x: x.max() - x.min())
    names = list(swing.sort_values().index)          # largest swing on top
    y = np.arange(len(names))
    lim = 1.08 * 100 * float(ef[ef.horizon_yr.isin(ROWS)].cost_rel_change.abs().max())
    fig, axes = plt.subplots(len(ROWS), 3, figsize=(DOUBLE, 0.62 * DOUBLE), sharex=True)
    for i, h in enumerate(ROWS):
        for j, m in enumerate(W.METRICS):
            ax = axes[i, j]
            d = ef[(ef.metric == m) & (ef.horizon_yr == h)].set_index(["param", "end"])
            lo = np.array([100 * d.loc[(n, "low"), "cost_rel_change"] for n in names])
            hi = np.array([100 * d.loc[(n, "high"), "cost_rel_change"] for n in names])
            ax.barh(y, lo, height=0.62, color="#0000ff", lw=0, zorder=3, label="Low end of range")
            ax.barh(y, hi, height=0.62, color="#ff0000", lw=0, zorder=3, label="High end of range")
            ax.axvline(0.0, color=COLOURS["net"], lw=0.6, zorder=4)
            ax.set_xlim(-lim, lim)
            ax.set_yticks(y)
            ax.set_yticklabels(names if j == 0 else [], fontsize=5.4)
            ax.grid(True, axis="x", color=COLOURS["grid"], lw=0.4, zorder=0)
            ax.set_axisbelow(True)
            ax.tick_params(axis="x", labelsize=5.6)
            if i == len(ROWS) - 1:
                ax.set_xlabel("Change in least cost (%)", fontsize=5.8)
            panel_label(ax, "abcdef"[3 * i + j], dx=-0.12 if j else -0.75, dy=1.1)
    hl = axes[0, 0].get_legend_handles_labels()
    fig.legend(*hl, loc="lower center", ncol=2, fontsize=6.0, frameon=False, bbox_to_anchor=(0.6, 0.0))
    fig.subplots_adjust(left=0.2, right=0.98, wspace=0.12, hspace=0.42, top=0.93, bottom=0.16)
    save(fig, "figW12_1_robustness")


def main() -> int:
    configure()
    fig_robustness()
    print("figures done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
