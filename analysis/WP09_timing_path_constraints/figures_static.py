"""Figures of WP9 steps 3-6 (styles as WP6 figures.py and upstream common.py; no method text in
figures, notes here and in the README).

figW9_5_reversal  credit per unit relative to permanent removal r_{i,m} = 1/D_{i,m} against mean
                  storage time, TH = 50 and 100 yr (rows), for the four families of the agricultural
                  measures (columns; afforestation with its two time constants scaled together;
                  species removal against gas lifetime, r divided by iGTP). One line per metric; the
                  shaded band between the lowest and highest line is where eq. 30 against permanent
                  removal holds (R4): a measure whose cost ratio to BECCS (marker, y = c_i/c_BECCS;
                  for methane removal divided by iGTP_CH4) lies in the band changes rank against
                  BECCS between two metrics. Layout: quantity against mean storage
                  time, log axis, one line per case.
figW9_6_pareto    two slices of the eps-constraint frontier (slices for figures only):
                  least cost / C*_CT against eps_dT with eps_CT = 1 (a) and against eps_dT with
                  eps_CRF = 1 (b), the third level 0; TH 20, 50, 100, 150 yr in the one-hue ramp of
                  WP6, solid with caps, dashed without; a capped curve stops where the grid point
                  is unattainable. Layout: cost against constraint level.
figW9_7_blend     least cost over the theta simplex (eq. 37, step 0.1), with caps, TH 50 and 100 yr,
                  relative to the cheapest pure metric; grey = unattainable within capacity. Ternary
                  layout, the usual display of three weights summing to one.
figW9_8_gasmetric least cost of one basket per gas under its own metric (rows CH4 metric, columns
                  N2O metric), relative to CT for both gases, without caps (a-d) and with caps (e-h),
                  TH 20, 50, 100, 150 yr; hatched = unattainable within capacity. Layout as WP6
                  figW6_3 (matrix of portfolios against metrics).
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

import static as ST  # noqa: E402
from common import COLOURS, DOUBLE, configure, panel_label  # noqa: E402  (upstream, read-only)

INK, MUTED, NA = "#2a2a2a", "#7a7a7a", "#d9d9d9"
METRIC_STYLE = {"CRF": ("#0000ff", "-", "Cumulative radiative forcing"),
                "dT": ("#ff8c00", "-", "End-of-horizon temperature"),
                "CT": ("#800080", "-", "Cumulative temperature")}
METRIC_SHORT = {"CRF": "CRF", "dT": "$\\Delta T$", "CT": "CT"}
#: metric markers, staggered along the reversal curves, keep CRF and CT apart in grey scale
METRIC_MARKER = {"CRF": "o", "dT": "s", "CT": "^"}
#: label anchor (data coordinates, alignment) of each agricultural measure: every label sits in
#: empty space, joined to its diamond by a leader line, so no text overlaps a curve or the band
REVERSAL_LABEL = {"soil_carbon": (2.0, 0.62, "left"), "biochar": (900.0, 0.18, "right"),
                  "wood_products": (1.3, 0.80, "left"), "afforestation": (1.5, 0.55, "left"),
                  "methane_removal": (900.0, 0.32, "right")}
TH_RAMP = {20.0: "#0000ff", 50.0: "#008000", 100.0: "#ff8c00", 150.0: "#ff0000"}
#: one marker per horizon, so the horizon stays identifiable in grey-scale print
TH_MARKER = {20.0: "o", 50.0: "s", 100.0: "^", 150.0: "D"}
FAMILY_TITLE = {"exponential": "First-order release", "fixed_term": "Fixed-term storage",
                "afforestation": "Afforestation", "species_removal": "Species removal"}
MEASURE_LABEL = {"soil_carbon": "Soil carbon", "biochar": "Biochar", "wood_products": "Wood products",
                 "afforestation": "Afforestation", "methane_removal": "Methane removal"}


def save(fig, name):
    ST.FIG.mkdir(exist_ok=True)
    fig.savefig(ST.FIG / f"{name}.pdf")
    fig.savefig(ST.FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"  figure -> figures/{name}.pdf")


def grid(ax, axis="both"):
    ax.grid(True, axis=axis, color=COLOURS["grid"], lw=0.4, zorder=0)
    ax.set_axisbelow(True)


def fig_reversal():
    mp = pd.read_csv(ST.OUT / "reversal_map.csv")
    pt = pd.read_csv(ST.OUT / "reversal_points.csv")
    fams = list(FAMILY_TITLE)
    rows = (50.0, 100.0)
    fig, axes = plt.subplots(len(rows), len(fams), figsize=(DOUBLE, 0.56 * DOUBLE), sharex=True)
    for i, h in enumerate(rows):
        for j, fam in enumerate(fams):
            ax = axes[i, j]
            g = mp[(mp.horizon_yr == h) & (mp.family == fam)].sort_values("x_yr")
            ax.fill_between(g.x_yr, g.band_lo, g.band_hi, color=COLOURS["grid"], lw=0, zorder=1)
            for k, m in enumerate(ST.METRICS):
                c, ls, _ = METRIC_STYLE[m]
                ax.plot(g.x_yr, g[f"r_{m}"], color=c, ls=ls, lw=1.1, zorder=3, marker=METRIC_MARKER[m],
                        ms=2.4, markevery=(0.04 + 0.03 * k, 0.11))
            ax.axhline(0.0, color=MUTED, lw=0.5, zorder=2)
            p = pt[(pt.horizon_yr == h) & (pt.family == fam)]
            for _, r in p.iterrows():
                ax.plot(r.x_yr, r.y, marker="D", ms=3.4, color=INK, zorder=5)
                x, y, ha = REVERSAL_LABEL[r.measure]
                ax.annotate(MEASURE_LABEL[r.measure], (r.x_yr, r.y), xytext=(x, y), textcoords="data",
                            fontsize=5.0, color=INK, ha=ha, va="center", zorder=6,
                            arrowprops=dict(arrowstyle="-", lw=0.4, color=INK, shrinkA=1.5, shrinkB=2.5))
            ax.set_xscale("log")
            ax.set_xlim(1, 1000)
            grid(ax)
            ax.tick_params(labelsize=5.6)
            if i == len(rows) - 1:
                ax.set_xlabel("Gas lifetime (yr)" if fam == "species_removal" else "Mean storage time (yr)",
                              fontsize=5.8)
            if j == 0:
                ax.set_ylabel("Credit per unit relative to\npermanent removal", fontsize=5.8)
            if fam == "species_removal":
                ax.set_ylabel("Credit / iGTP of the gas", fontsize=5.8)
            panel_label(ax, "abcdefgh"[i * len(fams) + j], dx=-0.3, dy=1.1)
    hl = [Line2D([], [], color=METRIC_STYLE[m][0], lw=1.1, marker=METRIC_MARKER[m], ms=2.4,
                 label=METRIC_STYLE[m][2]) for m in ST.METRICS]
    hl.append(Line2D([], [], color=INK, marker="D", ms=3.4, lw=0, label="Agricultural measure, cost relative to BECCS"))
    hl.append(plt.Rectangle((0, 0), 1, 1, color=COLOURS["grid"], label="Ranking against BECCS depends on the metric"))
    fig.legend(handles=hl, loc="lower center", ncol=3, fontsize=5.6, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.08, right=0.99, wspace=0.5, hspace=0.36, top=0.94, bottom=0.17)
    save(fig, "figW9_5_reversal")


def ratio_ticks(cb, vmax):
    ticks = [t for t in (0.8, 1.0, 1.5, 2.0, 3.0, 4.0) if cb.vmin <= t <= vmax]
    cb.ax.yaxis.set_major_locator(FixedLocator(ticks))
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    cb.ax.yaxis.set_minor_formatter(NullFormatter())


def fig_pareto():
    pa = pd.read_csv(ST.OUT / "pareto.csv")
    o6 = pd.read_csv(ST.WP6 / "optima.csv")
    o6 = o6[(o6.ch4 == ST.W.CH4) & (o6.metric == "CT")]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.38 * DOUBLE), sharey=True)
    slices = (("CT", "a", "$\\varepsilon_{\\mathrm{CT}}$ = 1"), ("CRF", "b", "$\\varepsilon_{\\mathrm{CRF}}$ = 1"))
    for ax, (fixed, letter, title) in zip(axes, slices):
        other = [m for m in ("CRF", "CT") if m != fixed][0]
        for caps, ls in (("capped", "-"), ("uncapped", "--")):
            for h, c in TH_RAMP.items():
                g = pa[(pa.horizon_yr == h) & (pa.caps == caps) & (pa[f"eps_{fixed}"] == 1.0) &
                       (pa[f"eps_{other}"] == 0.0)].sort_values("eps_dT")
                g = g[g.feasible]
                ref = float(o6[(o6.horizon_yr == h) & (o6.caps == caps)].cost_bn_usd.iloc[0]) \
                    if bool(o6[(o6.horizon_yr == h) & (o6.caps == caps)].attainable.iloc[0]) else np.nan
                if not len(g) or not np.isfinite(ref):
                    continue
                ax.plot(100 * g.eps_dT, g.cost_bn_usd / ref, color=c, ls=ls, lw=1.1, marker=TH_MARKER[h],
                        ms=2.2)
        ax.set_xlabel("Required end-of-horizon temperature compensation $\\varepsilon_{\\Delta T}$ (%)", fontsize=5.8)
        ax.set_xlim(0, 100)
        grid(ax)
        ax.tick_params(labelsize=5.6)
        panel_label(ax, letter, dx=-0.12, dy=1.08)
    axes[0].set_ylabel("Least cost / $C^*_{\\mathrm{CT}}$", fontsize=5.8)
    hl = [Line2D([], [], color=c, lw=1.1, marker=TH_MARKER[h], ms=2.2, label=f"$T_H$ = {h:g} yr")
          for h, c in TH_RAMP.items()]
    hl += [Line2D([], [], color=MUTED, lw=1.1, ls="-", label="With capacity limits"),
           Line2D([], [], color=MUTED, lw=1.1, ls="--", label="Without capacity limits")]
    axes[0].legend(handles=hl, loc="upper left", fontsize=5.4, frameon=False)
    fig.tight_layout()
    save(fig, "figW9_6_pareto")


def _ternary(th):
    """(theta_CRF, theta_dT, theta_CT) -> 2-D: CT at (0, 0), CRF at (1, 0), dT at the apex."""
    th = np.asarray(th, float)
    return th[:, 0] + 0.5 * th[:, 1], th[:, 1] * np.sqrt(3) / 2


def fig_blend():
    bl = pd.read_csv(ST.OUT / "blend.csv")
    hs = (50.0, 100.0)
    fig, axes = plt.subplots(1, len(hs), figsize=(0.72 * DOUBLE, 0.36 * DOUBLE))
    vals = []
    for h in hs:
        g = bl[(bl.horizon_yr == h) & (bl.caps == "capped")]
        vals.append(g[g.attainable].cost_bn_usd / g[g.attainable].cost_bn_usd.min())
    norm = LogNorm(vmin=1.0, vmax=float(max(v.max() for v in vals)))
    for ax, h, letter in zip(axes, hs, "ab"):
        g = bl[(bl.horizon_yr == h) & (bl.caps == "capped")].reset_index(drop=True)
        th = g[["theta_CRF", "theta_dT", "theta_CT"]].values
        x, y = _ternary(th)
        tri = mtri.Triangulation(x, y)
        cmin = g[g.attainable].cost_bn_usd.min()
        z = np.where(g.attainable, g.cost_bn_usd / cmin, np.nan)
        bad = np.isnan(z)[tri.triangles].any(axis=1)
        tri.set_mask(bad)
        zz = np.where(np.isnan(z), 1.0, z)
        tp = ax.tripcolor(tri, zz, cmap="Blues", norm=norm, shading="gouraud")
        tri_bad = mtri.Triangulation(x, y)
        tri_bad.set_mask(~bad)
        if bad.any():
            ax.tripcolor(tri_bad, np.zeros(len(x)), cmap=matplotlib.colors.ListedColormap([NA]), shading="flat")
        ax.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], color=INK, lw=0.6)
        for (px, py), lab, ha, va in (((0, 0), "CT", "right", "top"), ((1, 0), "CRF", "left", "top"),
                                      ((0.5, np.sqrt(3) / 2), "$\\Delta T$", "center", "bottom")):
            ax.text(px, py, lab, ha=ha, va=va, fontsize=6.2, color=INK)
        ax.set_xlim(-0.14, 1.16)   # room for the corner labels inside the axes
        ax.set_ylim(-0.10, 0.97)
        ax.set_aspect("equal")
        ax.axis("off")
        panel_label(ax, letter, dx=-0.02, dy=1.08)
    cb = fig.colorbar(tp, ax=list(axes), fraction=0.03, pad=0.04)
    ratio_ticks(cb, norm.vmax)
    cb.set_label("Least cost / cheapest pure metric", fontsize=5.8)
    cb.ax.tick_params(labelsize=5.4)
    hl = [plt.Rectangle((0, 0), 1, 1, color=NA, label="Not attainable within capacity")]
    fig.legend(handles=hl, loc="lower center", fontsize=5.6, frameon=False, bbox_to_anchor=(0.45, 0.0))
    save(fig, "figW9_7_blend")


def fig_gasmetric():
    gp = pd.read_csv(ST.OUT / "gasmetric_pure.csv")
    hs = (20.0, 50.0, 100.0, 150.0)
    order = list(ST.METRICS)
    ratios = []
    for caps in ("uncapped", "capped"):
        for h in hs:
            g = gp[(gp.horizon_yr == h) & (gp.caps == caps)]
            ref = float(g[(g.metric_CH4 == "CT") & (g.metric_N2O == "CT")].cost_bn_usd.iloc[0])
            ratios.append(g.cost_bn_usd / ref)
    vmax = float(np.nanmax([r.max() for r in ratios]))
    norm = LogNorm(vmin=1.0, vmax=vmax)          # CT for both gases is the cheapest cell at every TH
    fig, axes = plt.subplots(2, len(hs), figsize=(DOUBLE, 0.5 * DOUBLE))
    for i, caps in enumerate(("uncapped", "capped")):
        for j, h in enumerate(hs):
            ax = axes[i, j]
            g = gp[(gp.horizon_yr == h) & (gp.caps == caps)]
            ref = g[(g.metric_CH4 == "CT") & (g.metric_N2O == "CT")].cost_bn_usd.iloc[0]
            C = g.pivot(index="metric_CH4", columns="metric_N2O", values="cost_bn_usd").loc[order, order] / ref
            A = g.pivot(index="metric_CH4", columns="metric_N2O", values="attainable").loc[order, order]
            im = ax.imshow(np.where(A.values.astype(bool), C.values, np.nan), cmap="Blues", norm=norm)
            for a in range(3):
                for b in range(3):
                    if not bool(A.values[a, b]):
                        ax.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, facecolor=NA, edgecolor="white",
                                                   hatch="////", lw=0))
                        continue
                    v = C.values[a, b]
                    ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=5.6,
                            color="white" if v > 1.6 else INK)
            labs = [METRIC_SHORT[m] for m in order]
            ax.set_xticks(range(3))
            ax.set_xticklabels(labs, fontsize=5.8)
            ax.set_yticks(range(3))
            ax.set_yticklabels(labs if j == 0 else [], fontsize=5.8)
            if i == 1:
                ax.set_xlabel("N$_2$O metric", fontsize=5.8)
            if j == 0:
                ax.set_ylabel(("Without" if caps == "uncapped" else "With") + " capacity limits\nCH$_4$ metric",
                              fontsize=5.8)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.tick_params(length=0)
            panel_label(ax, "abcdefgh"[i * len(hs) + j], dx=-0.32 if j == 0 else -0.12, dy=1.14)
    cb = fig.colorbar(im, ax=list(axes.ravel()), fraction=0.02, pad=0.02)
    ratio_ticks(cb, vmax)
    cb.set_label("Least cost / CT for both gases", fontsize=5.8)
    cb.ax.tick_params(labelsize=5.4)
    save(fig, "figW9_8_gasmetric")


def main() -> int:
    configure()
    fig_reversal()
    fig_pareto()
    fig_blend()
    fig_gasmetric()
    print("figures_static done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
