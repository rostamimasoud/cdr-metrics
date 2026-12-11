"""WP7 figures (figures/), non-fossil methane.

  figW7_1_noregret   metric sensitivity Delta_i (eq. 20) for each measure (rows) and TH (columns),
                     with membership of the no-regret set N (eq. 19) marked by a dot;
                     a: all measures at t = 0, with caps (Delta_i only where every metric is
                     attainable; N only where alpha_R was solved, 20 and 50 yr);
                     b: all measures at t = 0, without caps (stand-in, every TH);
                     c: deployment timing free (WP9), with caps.
                     Layout: measure x horizon grid with cell values, as the WP6 evaluation-matrix
                     heatmap (figW6_3); one-hue sequential map (matplotlib Blues), light = small.
  figW7_2_fixedmix   value of re-optimisation, fixed-mix cost / C*_m - 1, against TH, one
                     line per pair (mix of metric n scaled to metric m); a without caps, b with caps,
                     hollow marks where the scaled mix exceeds a capacity (flagged,
                     not repaired). Layout: cost against horizon, as WP6 figW6_2 b.

Colours of figW7_2 (colour-contrast check, light background, all pairs): pair groups CRF <-> CT #0000ff,
mix scaled to dT #ff8c00, dT mix scaled to CRF or CT #ff0000 - all pass (contrast warning for
#ff8c00, so every line also has a marker for its source mix and a direct label). The WP5 metric
colours are not reused here: as three lines in one panel their blue-purple pair fails the
all-pairs check. No method notes inside the figures.
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import wp7 as W  # noqa: E402
from common import COLOURS, DOUBLE, configure, panel_label  # noqa: E402  (upstream, read-only)

INK, MUTED = "#2a2a2a", "#7a7a7a"
LABEL = {"soil_carbon": "Soil carbon", "biochar": "Biochar", "wood_products": "Wood products",
         "afforestation": "Afforestation", "beccs": "BECCS", "methane_removal": "Methane removal"}
MET = {"CRF": "CRF", "dT": "$\\Delta T$", "CT": "CT"}
SRC_MARK = {"CRF": "o", "dT": "s", "CT": "^"}
#: (n, m) -> (colour, line style)
PAIR_STYLE = {("CRF", "CT"): ("#0000ff", "-"), ("CT", "CRF"): ("#0000ff", (0, (4, 2))),
              ("CRF", "dT"): ("#ff8c00", "-"), ("CT", "dT"): ("#ff8c00", (0, (4, 2))),
              ("dT", "CRF"): ("#ff0000", "-"), ("dT", "CT"): ("#ff0000", (0, (4, 2)))}


def save(fig, name):
    W.FIG.mkdir(exist_ok=True)
    fig.savefig(W.FIG / f"{name}.pdf")
    fig.savefig(W.FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"  figure -> figures/{name}.pdf")


def grid(ax, axis="both"):
    ax.grid(True, axis=axis, color=COLOURS["grid"], lw=0.4, zorder=0)
    ax.set_axisbelow(True)


def _heat(ax, D, N, title, letter, vmax):
    """D: (measures x TH) Delta with NaN where undefined; N: same shape bool (member) or NaN."""
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#f0f0ee")
    im = ax.imshow(np.ma.masked_invalid(D), cmap=cmap, vmin=0.0, vmax=vmax, aspect="auto")
    for i in range(D.shape[0]):
        for j in range(D.shape[1]):
            if np.isfinite(D[i, j]):
                ax.text(j, i, f"{D[i, j]:.2f}", ha="center", va="center", fontsize=4.8,
                        color="white" if D[i, j] > 0.6 * vmax else INK)
            if N[i, j] == 1.0:
                ax.plot(j + 0.33, i - 0.28, marker="o", ms=2.2, color=INK, ls="none")
            elif np.isfinite(D[i, j]) and not np.isfinite(N[i, j]):
                # Delta defined but N not determined (no alpha_R at this TH)
                ax.plot(j + 0.33, i - 0.28, marker="o", ms=2.2, mfc="none", mec=INK, mew=0.5, ls="none")
    ax.set_xticks(range(len(W.HORIZONS)))
    ax.set_xticklabels([f"{h:g}" for h in W.HORIZONS], fontsize=5.6)
    ax.set_xlabel("Time horizon $T_H$ (yr)")
    ax.set_yticks(range(len(W.NAMES)))
    ax.set_yticklabels([LABEL[n] for n in W.NAMES], fontsize=5.8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    panel_label(ax, letter, dx=-0.08 if letter != "a" else -0.42, dy=1.08)
    return im


def fig_noregret():
    dl = pd.read_csv(W.OUT / "delta.csv")
    nr = pd.read_csv(W.OUT / "noregret.csv")
    tm = pd.read_csv(W.OUT / "noregret_timing.csv")
    dl, nr = dl[dl.ch4 == "non_fossil"], nr[nr.ch4 == "non_fossil"]
    shape = (len(W.NAMES), len(W.HORIZONS))
    panels = []
    for caps in ("capped", "uncapped"):
        D, N = np.full(shape, np.nan), np.full(shape, np.nan)
        for j, h in enumerate(W.HORIZONS):
            d = dl[(dl.caps == caps) & (dl.horizon_yr == h)].set_index("measure")
            r = nr[(nr.caps == caps) & (nr.horizon_yr == h)].iloc[0]
            for i, n in enumerate(W.NAMES):
                if n in d.index:
                    D[i, j] = float(d.loc[n, "delta"])
                if bool(r.alpha_R) and isinstance(r.N, str):
                    N[i, j] = float(n in r.N.split(","))
        panels.append((D, N))
    D, N = np.full(shape, np.nan), np.full(shape, np.nan)
    for j, h in enumerate(W.HORIZONS):
        r = tm[(tm.caps == "capped") & (tm.horizon_yr == h)].iloc[0]
        for i, n in enumerate(W.NAMES):
            if np.isfinite(r.get(f"delta_{n}", np.nan)):
                D[i, j] = float(r[f"delta_{n}"])
            if bool(r.defined) and isinstance(r.N, str):
                N[i, j] = float(n in r.N.split(","))
    panels.append((D, N))
    vmax = float(np.nanmax([np.nanmax(p[0]) for p in panels]))
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 0.36 * DOUBLE), sharey=True)
    titles = ("All measures at $t$ = 0, with caps", "All measures at $t$ = 0, without caps",
              "Deployment timing free, with caps")
    fig.subplots_adjust(left=0.1, right=0.89, bottom=0.25, top=0.86, wspace=0.08)
    for ax, (D, N), title, letter in zip(axes, panels, titles, "abc"):
        im = _heat(ax, D, N, title, letter, vmax)
    cax = fig.add_axes([0.905, 0.25, 0.011, 0.61])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Metric sensitivity $\\Delta_i$", fontsize=6)
    cb.ax.tick_params(labelsize=5.4)
    h = [Line2D([], [], marker="o", ms=2.6, color=INK, ls="none", label="In the no-regret set $\\mathcal{N}$"),
         Line2D([], [], marker="o", ms=2.6, mfc="none", mec=INK, mew=0.5, ls="none",
                label="No-regret set not determined"),
         Line2D([], [], marker="s", ms=5, color="#f0f0ee", ls="none", label="Not defined")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), fontsize=5.6, frameon=False)
    save(fig, "figW7_1_noregret")


def fig_fixedmix():
    f = pd.read_csv(W.OUT / "fixedmix.csv")
    f = f[(f.ch4 == "non_fossil") & (f.m != f.n)]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.4 * DOUBLE), sharey=True)
    for ax, caps, letter, title in zip(axes, ("uncapped", "capped"), "ab", ("Without caps", "With caps")):
        for (n, m), (c, ls) in PAIR_STYLE.items():
            d = f[(f.caps == caps) & (f.n == n) & (f.m == m) & f.value_reopt_rel.notna()].sort_values("horizon_yr")
            if d.empty:
                continue
            y = 100 * d.value_reopt_rel
            ax.plot(d.horizon_yr, y, color=c, ls=ls, lw=1.0, zorder=2)
            ins = d.within_caps.values
            ax.scatter(d.horizon_yr[ins], y[ins], color=c, marker=SRC_MARK[n], s=14, zorder=3,
                       edgecolor="white", lw=0.4)
            ax.scatter(d.horizon_yr[~ins], y[~ins], facecolor="white", edgecolor=c, marker=SRC_MARK[n], s=14,
                       lw=0.8, zorder=3)
        ax.axhline(0.0, color=INK, lw=0.6)
        ax.set_xticks(W.HORIZONS)
        ax.set_xticklabels([f"{h:g}" for h in W.HORIZONS])
        ax.set_xlabel("Time horizon $T_H$ (yr)")
        grid(ax)
        panel_label(ax, letter, dx=-0.1, dy=1.06)
    axes[0].set_ylabel("Fixed-mix cost above re-optimised (%)")
    handles = [Line2D([], [], color=c, ls=ls, marker=SRC_MARK[n], ms=3.5, lw=1.0,
                      label=f"{MET[n]} mix scaled to {MET[m]}") for (n, m), (c, ls) in PAIR_STYLE.items()]
    handles.append(Line2D([], [], color=MUTED, marker="o", mfc="white", ls="none", ms=3.5,
                          label="Scaled mix exceeds a capacity"))
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), fontsize=5.6)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    save(fig, "figW7_2_fixedmix")


def main() -> int:
    configure()
    fig_noregret()
    fig_fixedmix()
    print("figures done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
