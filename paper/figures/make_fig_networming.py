"""Fig. 4 of the manuscript: net warming of the three metric-specific optima, with insets.

Same two panels as figW6_5_temperature (dT_net(t) of the three metric-specific optima and of
no action, TH = 50 yr capped and TH = 100 yr uncapped), plus an inset
in each panel that magnifies the first 30 years, where the CRF/CT early cooling and the
endpoint optimum's late start differ most.

Run: bash analysis/py.sh paper/figures/make_fig_networming.py   (writes paper/figures/Fig_networming.pdf/.png)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from mpl_toolkits.axes_grid1.inset_locator import inset_axes  # noqa: E402

HERE = Path(__file__).resolve().parent
RP = HERE.parent.parent / "analysis"
sys.path.insert(0, str(RP / "WP06_optimal_robust_portfolios"))

import wp6 as W  # noqa: E402
from common import COLOURS, DOUBLE, configure, panel_label  # noqa: E402  (upstream, read-only)

INK, MUTED = "#2a2a2a", "#7a7a7a"
#: colour, marker, label; markers keep the near-coincident CRF and CT curves apart in grey scale
METRIC_STYLE = {"CRF": ("#0000ff", "o", "CRF"), "dT": ("#ff8c00", "s", "$\\Delta T$"),
                "CT": ("#800080", "^", "CT")}
NF = "non_fossil"
ZOOM = 30.0  # inset window (yr)


def main() -> int:
    configure()
    ser = pd.read_csv(W.OUT / "series.csv.gz")
    ser = ser[ser.ch4 == NF]
    P = {h: W.problem(NF, h) for h in (50.0, 100.0)}
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.40 * DOUBLE), sharey=True)
    for ax, (h, caps), letter in zip(axes, ((50.0, "capped"), (100.0, "uncapped")), "ab"):
        t = W.SERIES_T
        # inset in the lower right, where every curve is positive, so it hides no data
        axi = inset_axes(ax, width="40%", height="30%", loc="lower right", borderpad=1.2)
        for a in (ax, axi):
            a.plot(t, 1e3 * P[h].dte.eval(t), color=MUTED, lw=1.0, ls=(0, (4, 2)), label="No measures")
        for k, (m, (c, mk, lab)) in enumerate(METRIC_STYLE.items()):
            s = ser[(ser.metric == m) & (ser.horizon_yr == h) & (ser.caps == caps)].sort_values("t_yr")
            for a in (ax, axi):
                a.plot(s.t_yr, 1e3 * s.dT_net_K, color=c, lw=1.2, marker=mk, ms=2.6,
                       markevery=(0.02 + 0.03 * k, 0.1), label=f"Optimum for {lab}")
        ax.axhline(0.0, color=INK, lw=0.5)
        ax.axvline(h, color=COLOURS["grid"], lw=0.8, ls=":")
        ax.set_xlim(0, 200)
        ax.set_xlabel("Year from present")
        ax.grid(True, axis="y", color=COLOURS["grid"], lw=0.4, zorder=0)
        ax.set_axisbelow(True)
        panel_label(ax, letter, dx=-0.12, dy=1.08)
        # inset: first ZOOM years
        sub = ser[(ser.horizon_yr == h) & (ser.caps == caps) & (ser.t_yr <= ZOOM)]
        lo = min(1e3 * sub.dT_net_K.min(), 0.0)
        hi = 1e3 * P[h].dte.eval([ZOOM])[0]
        axi.axhline(0.0, color=INK, lw=0.4)
        axi.set_xlim(0, ZOOM)
        axi.set_ylim(1.12 * lo, 1.12 * hi)
        axi.tick_params(labelsize=5.0, length=1.6, pad=1.0)
        axi.set_facecolor("white")
        for sp in axi.spines.values():
            sp.set_linewidth(0.5)
    axes[0].set_ylabel("Net warming $\\Delta T_{net}$ (mK)")
    axes[0].legend(loc="upper left", fontsize=5.8)
    fig.tight_layout()
    fig.savefig(HERE / "Fig_networming.pdf")
    fig.savefig(HERE / "Fig_networming.png", dpi=600)
    plt.close(fig)
    print("figure -> paper/figures/Fig_networming.pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
