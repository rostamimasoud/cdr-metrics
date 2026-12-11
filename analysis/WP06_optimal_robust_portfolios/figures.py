"""WP6 figures (figures/), non-fossil methane, all measures deployed at t = 0.

  figW6_1_composition  share of B_{E,m} delivered by each measure in the metric-specific optimum
                       (alpha_i b_im / B_Em) against TH, one panel per metric; hatched bars where
                       the capped problem is not attainable and the uncapped optimum stands in. Layout: composition against the policy horizon.
  figW6_2_cost         a: C*_m against TH for the three metrics and C(alpha_R), capped (solid,
                       where attainable) and uncapped (dashed); b: cost of metric ambiguity
                       dC_amb / min_m C*_m. Layout: cost against horizon.
  figW6_3_matrices     evaluation matrix E_{m|n} (rows: metric m used to evaluate; columns:
                       metric n the portfolio was optimised for), uncapped, TH = 20, 50, 100 yr,
                       cells annotated with E and the relative regret R_{m|n} / C*_m.
                       Layout: regret table of robust decision analysis, drawn as a heatmap.
  figW6_4_frontier     minimax-shortfall frontier: worst-case shortfall max_m [1 - E_m]_+ against
                       budget K / min_m C*_m, capped and uncapped, TH = 20, 50, 100, 150 yr.
                       Layout: cost against residual-warming frontier.
  figW6_5_temperature  dT_net(t) of the three metric-specific optima and of no action, TH = 50 yr
                       capped and TH = 100 yr uncapped. Layout: standard panel layout.

Colours: measures #ff8c00 #0000ff #8b4513 #008000 #800080 #ff0000; metrics #0000ff #ff8c00 #800080
(each also with its own marker); horizons #0000ff #008000 #ff8c00 #ff0000; the E matrix uses the
sequential viridis map, monotonic in lightness, so it stays readable in grey-scale print.
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LogNorm, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

import wp6 as W  # noqa: E402
from common import COLOURS, DOUBLE, configure, panel_label  # noqa: E402  (upstream, read-only)

INK, MUTED = "#2a2a2a", "#7a7a7a"
MEASURE_STYLE = {"soil_carbon": ("#ff8c00", "Soil carbon"), "biochar": ("#0000ff", "Biochar"),
                 "wood_products": ("#8b4513", "Wood products"), "afforestation": ("#008000", "Afforestation"),
                 "beccs": ("#800080", "BECCS"), "methane_removal": ("#ff0000", "Methane removal")}
METRIC_STYLE = {"CRF": ("#0000ff", "o", "CRF"), "dT": ("#ff8c00", "s", "$\\Delta T$"), "CT": ("#800080", "^", "CT")}
METRIC_TITLE = {"CRF": "Cumulative radiative forcing", "dT": "End-of-horizon temperature",
                "CT": "Cumulative temperature"}
TH_RAMP = {20.0: "#0000ff", 50.0: "#008000", 100.0: "#ff8c00", 150.0: "#ff0000"}
NF = "non_fossil"


def save(fig, name):
    W.FIG.mkdir(exist_ok=True)
    fig.savefig(W.FIG / f"{name}.pdf")
    fig.savefig(W.FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"  figure -> figures/{name}.pdf")


def grid(ax, axis="both"):
    ax.grid(True, axis=axis, color=COLOURS["grid"], lw=0.4, zorder=0)
    ax.set_axisbelow(True)


def log_ticks(ax, ticks, axis="y"):
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def fig_composition():
    opt = pd.read_csv(W.OUT / "optima.csv")
    opt = opt[opt.ch4 == NF]
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 0.36 * DOUBLE), sharey=True)
    x = np.arange(len(W.HORIZONS))
    for ax, m, letter in zip(axes, W.METRICS, "abc"):
        for j, h in enumerate(W.HORIZONS):
            c = opt[(opt.metric == m) & (opt.horizon_yr == h) & (opt.caps == "capped")].iloc[0]
            capped = bool(c.attainable)
            r = c if capped else opt[(opt.metric == m) & (opt.horizon_yr == h) & (opt.caps == "uncapped")].iloc[0]
            bottom = 0.0
            for n, (col, _) in MEASURE_STYLE.items():
                v = max(float(r[f"cool_share_{n}"]), 0.0)
                if v <= 0:
                    continue
                ax.bar(j, v, bottom=bottom, width=0.72, color=col, edgecolor="white", lw=0.6,
                       hatch=None if capped else "////")
                bottom += v
        ax.set_xticks(x)
        ax.set_xticklabels([f"{h:g}" for h in W.HORIZONS])
        ax.set_xlabel("Time horizon $T_H$ (yr)")
        ax.set_ylim(0, 1.0)
        grid(ax, "y")
        panel_label(ax, letter, dx=-0.12, dy=1.1)
    axes[0].set_ylabel("Share of the metric-$m$ target\ndelivered by each measure")
    handles = [Patch(color=c, label=lab) for c, lab in MEASURE_STYLE.values()]
    handles.append(Patch(facecolor="white", edgecolor=MUTED, hatch="////", label="Not attainable within capacity (uncapped)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12), fontsize=5.8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "figW6_1_composition")


def fig_cost():
    opt = pd.read_csv(W.OUT / "optima.csv")
    rob = pd.read_csv(W.OUT / "robust.csv")
    opt, rob = opt[opt.ch4 == NF], rob[(rob.ch4 == NF) & rob.alpha_R_solved]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.38 * DOUBLE))
    ax = axes[0]
    for m, (c, mk, lab) in METRIC_STYLE.items():
        for caps, ls in (("capped", "-"), ("uncapped", (0, (4, 2)))):
            s = opt[(opt.metric == m) & (opt.caps == caps) & opt.attainable].sort_values("horizon_yr")
            ax.plot(s.horizon_yr, s.cost_bn_usd, color=c, ls=ls, lw=1.1, marker=mk, ms=2.6,
                    mfc=c if caps == "capped" else "white")
    for caps, ls in (("capped", "-"), ("uncapped", (0, (4, 2)))):
        s = rob[rob.caps == caps].sort_values("horizon_yr")
        ax.plot(s.horizon_yr, s.C_R_bn_usd, color=INK, ls=ls, lw=0.9, marker="D", ms=2.6,
                mfc=INK if caps == "capped" else "white", zorder=4)
    ax.set_yscale("log")
    log_ticks(ax, (100, 200, 500, 1000, 2000, 5000))
    ax.set_ylabel("Least cost (billion USD)")
    ax = axes[1]
    for caps, ls in (("capped", "-"), ("uncapped", (0, (4, 2)))):
        s = rob[rob.caps == caps].sort_values("horizon_yr")
        ax.plot(s.horizon_yr, 100 * s.dC_amb_rel, color=INK, ls=ls, lw=1.1, marker="D", ms=2.8,
                mfc=INK if caps == "capped" else "white")
    ax.set_ylim(0, None)
    ax.set_ylabel("Cost of metric ambiguity\n$\\Delta C_{amb}$ / min$_m C^*_m$ (%)")
    for ax, letter in zip(axes, "ab"):
        ax.set_xticks(W.HORIZONS)
        ax.set_xticklabels([f"{h:g}" for h in W.HORIZONS])
        ax.set_xlabel("Time horizon $T_H$ (yr)")
        grid(ax)
        panel_label(ax, letter, dx=-0.14, dy=1.08)
    handles = [Line2D([], [], color=c, marker=mk, ms=3, lw=1.1, label=f"$C^*_m$, {lab}") for c, mk, lab in METRIC_STYLE.values()]
    handles += [Line2D([], [], color=INK, marker="D", ms=3, lw=0.9, label="Simultaneous compliance $\\alpha_R$"),
                Line2D([], [], color=MUTED, lw=1.1, label="With capacity limits"),
                Line2D([], [], color=MUTED, lw=1.1, ls=(0, (4, 2)), label="Without capacity limits")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1), fontsize=5.8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "figW6_2_cost")


def fig_matrices():
    mat = pd.read_csv(W.OUT / "matrices.csv")
    mat = mat[(mat.ch4 == NF) & (mat.caps == "uncapped")]
    order = list(W.METRICS)
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 0.34 * DOUBLE))
    # sequential map, monotonic in lightness, so the matrix stays readable in grey-scale print
    norm = Normalize(vmin=np.log(0.35), vmax=np.log(2.1))
    for ax, h, letter in zip(axes, (20.0, 50.0, 100.0), "abc"):
        g = mat[mat.horizon_yr == h]
        E = g.pivot(index="m", columns="n", values="E").loc[order, order]
        R = g.pivot(index="m", columns="n", values="R_rel").loc[order, order]
        im = ax.imshow(np.log(E.values), cmap="viridis", norm=norm)
        for i in range(3):
            for j in range(3):
                e, r = E.values[i, j], R.values[i, j]
                ink = "white" if norm(np.log(e)) < 0.55 else INK
                txt = f"{e:.2f}" if i == j else f"{e:.2f}\n+{100 * r:.0f}%"
                ax.text(j, i, txt, ha="center", va="center", fontsize=5.8, color=ink)
        labs = [METRIC_STYLE[m][2] for m in order]
        ax.set_xticks(range(3))
        ax.set_xticklabels(labs)
        ax.set_yticks(range(3))
        ax.set_yticklabels(labs)
        ax.set_xlabel("Portfolio optimised for metric $n$")
        if letter == "a":
            ax.set_ylabel("Evaluated under metric $m$")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        panel_label(ax, letter, dx=-0.3, dy=1.12)
    cb = fig.colorbar(im, ax=list(axes), fraction=0.025, pad=0.02)
    cb.set_ticks(np.log([0.4, 0.6, 1.0, 1.5, 2.0]))
    cb.set_ticklabels(["0.4", "0.6", "1", "1.5", "2"])
    cb.set_label("$E_{m|n}$", fontsize=6.4)
    save(fig, "figW6_3_matrices")


def fig_frontier():
    fr = pd.read_csv(W.OUT / "frontier.csv")
    fr = fr[fr.ch4 == NF]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.38 * DOUBLE), sharey=True)
    for ax, caps, letter in zip(axes, W.CAPS, "ab"):
        for h, c in TH_RAMP.items():
            s = fr[(fr.caps == caps) & (fr.horizon_yr == h)].sort_values("k")
            ax.plot(s.K_rel, 100 * s.shortfall, color=c, lw=1.2, marker="o", ms=2.2, label=f"$T_H$ = {h:g} yr")
        ax.set_xlabel("Budget $K$ / min$_m C^*_m$")
        ax.set_xlim(1, None)
        ax.set_ylim(0, None)
        grid(ax)
        panel_label(ax, letter, dx=-0.12, dy=1.08)
    axes[0].set_ylabel("Worst-case shortfall\nmax$_m [1 - E_m]_+$ (%)")
    axes[1].legend(loc="upper right", fontsize=5.8)
    fig.tight_layout()
    save(fig, "figW6_4_frontier")


def fig_temperature():
    ser = pd.read_csv(W.OUT / "series.csv.gz")
    ser = ser[ser.ch4 == NF]
    P = {h: W.problem(NF, h) for h in (50.0, 100.0)}
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.38 * DOUBLE), sharey=True)
    for ax, (h, caps), letter in zip(axes, ((50.0, "capped"), (100.0, "uncapped")), "ab"):
        t = W.SERIES_T
        ax.plot(t, 1e3 * P[h].dte.eval(t), color=MUTED, lw=1.0, label="No measures")
        for m, (c, mk, lab) in METRIC_STYLE.items():
            s = ser[(ser.metric == m) & (ser.horizon_yr == h) & (ser.caps == caps)].sort_values("t_yr")
            ax.plot(s.t_yr, 1e3 * s.dT_net_K, color=c, lw=1.2, label=f"Optimum for {lab}")
        ax.axhline(0.0, color=INK, lw=0.5)
        ax.axvline(h, color=COLOURS["grid"], lw=0.8, ls=":")
        ax.set_xlim(0, 200)
        ax.set_xlabel("Year from present")
        grid(ax, "y")
        panel_label(ax, letter, dx=-0.12, dy=1.08)
    axes[0].set_ylabel("Net warming $\\Delta T_{net}$ (mK)")
    axes[0].legend(loc="upper left", fontsize=5.8)
    fig.tight_layout()
    save(fig, "figW6_5_temperature")


def main() -> int:
    configure()
    fig_composition()
    fig_cost()
    fig_matrices()
    fig_frontier()
    fig_temperature()
    print("figures done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
