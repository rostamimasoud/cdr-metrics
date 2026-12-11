"""WP9 figures (figures/), deployment-timing part, non-fossil methane, with capacity limits.

  figW9_1_schedules    least-cost deployment by start year, stacked by measure, for each metric
                       (columns) at TH = 50 and 100 yr (rows). Layout: standard panel layout.
  figW9_2_cost         a: least cost against TH with timing free (solid) and with every measure
                       at t = 0 (WP6, dashed), per metric, and the simultaneous-compliance
                       schedule; b: cost of metric ambiguity, timing free and at t = 0.
                       Layout: cost against horizon, as WP6 figW6_2.
  figW9_3_temperature  dT_net(t) of the least-cost schedules and of the simultaneous-compliance
                       schedule, TH = 50 and 100 yr, with no measures. Layout: standard panel layout.
  figW9_4_path         a, b: cost of a band |dT_net| <= eps on [0, TH] relative to the
                       least-cost schedule, against eps (TH = 50, 100 yr); c, d: residual warming
                       against budget. Layout: cost against residual-warming frontier.

Colours as WP4-WP6 (colour-contrast check passed for measures and metrics). Start years on the x axis of
figW9_1 are the decision times (every 10 yr). No method notes inside the figures.
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

import wp9 as W  # noqa: E402
from common import COLOURS, DOUBLE, configure, panel_label  # noqa: E402  (upstream, read-only)

INK, MUTED = "#2a2a2a", "#7a7a7a"
MEASURE_STYLE = {"soil_carbon": ("#ff8c00", "Soil carbon"), "biochar": ("#0000ff", "Biochar"),
                 "wood_products": ("#8b4513", "Wood products"), "afforestation": ("#008000", "Afforestation"),
                 "beccs": ("#800080", "BECCS"), "methane_removal": ("#ff0000", "Methane removal")}
METRIC_STYLE = {"CRF": ("#0000ff", "o", "CRF"), "dT": ("#ff8c00", "s", "$\\Delta T$"), "CT": ("#800080", "^", "CT")}
METRIC_TITLE = {"CRF": "Cumulative radiative forcing", "dT": "End-of-horizon temperature",
                "CT": "Cumulative temperature"}


def save(fig, name):
    W.FIG.mkdir(exist_ok=True)
    fig.savefig(W.FIG / f"{name}.pdf")
    fig.savefig(W.FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"  figure -> figures/{name}.pdf")


def grid(ax, axis="both"):
    ax.grid(True, axis=axis, color=COLOURS["grid"], lw=0.4, zorder=0)
    ax.set_axisbelow(True)


def fig_schedules():
    dep = pd.read_csv(W.OUT / "deployment.csv")
    dep = dep[dep.caps == "capped"]
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 0.6 * DOUBLE), sharey="row")
    for i, h in enumerate((50.0, 100.0)):
        times = W.times_for(h)
        for j, m in enumerate(W.METRICS):
            ax = axes[i, j]
            d = dep[(dep.horizon_yr == h) & (dep.schedule == m)]
            bottom = np.zeros(len(times))
            for n, (c, _) in MEASURE_STYLE.items():
                y = np.array([d[(d.measure == n) & (d.start_yr == t)].u_Mt.sum() / 1e3 for t in times])
                if np.any(y > 0):
                    ax.bar(times, y, bottom=bottom, width=7.0, color=c, edgecolor="white", lw=0.5)
                    bottom += y
            ax.set_xlim(-6, h)
            ax.set_xticks(times[::2] if len(times) > 6 else times)
            if i == 0:
                pass
            if j == 0:
                ax.set_ylabel(f"$T_H$ = {h:g} yr\nDeployment (Gt CO$_2$ or Gt CH$_4$)")
            if i == 1:
                ax.set_xlabel("Start year")
            grid(ax, "y")
            panel_label(ax, "abcdef"[3 * i + j], dx=-0.14, dy=1.1)
    handles = [Patch(color=c, label=lab) for c, lab in MEASURE_STYLE.values()]
    fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.04), fontsize=5.8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "figW9_1_schedules")


def log_ticks(ax, ticks):
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def fig_cost():
    s = pd.read_csv(W.OUT / "schedules.csv")
    s = s[s.caps == "capped"]
    rob6 = pd.read_csv(W.WP6_OUT / "robust.csv")
    rob6 = rob6[(rob6.ch4 == W.CH4) & (rob6.caps == "capped") & rob6.alpha_R_solved]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.38 * DOUBLE))
    ax = axes[0]
    for m, (c, mk, lab) in METRIC_STYLE.items():
        o = s[(s.kind == "metric optimum") & (s.metric == m)].sort_values("horizon_yr")
        oa = o[o.attainable]
        ax.plot(oa.horizon_yr, oa.cost_bn_usd, color=c, lw=1.2, marker=mk, ms=2.8)
        st = o[o.static_attainable]
        ax.plot(st.horizon_yr, st.static_cost_bn_usd, color=c, lw=1.0, ls=(0, (4, 2)), marker=mk, ms=2.6, mfc="white")
    r = s[(s.kind == "simultaneous compliance") & s.attainable].sort_values("horizon_yr")
    ax.plot(r.horizon_yr, r.cost_bn_usd, color=INK, lw=1.0, marker="D", ms=2.6)
    ax.plot(rob6.horizon_yr, rob6.C_R_bn_usd, color=INK, lw=0.9, ls=(0, (4, 2)), marker="D", ms=2.6, mfc="white")
    ax.set_yscale("log")
    log_ticks(ax, (100, 200, 500, 1000, 2000))
    ax.set_ylabel("Least cost (billion USD)")
    ax = axes[1]
    ax.plot(r.horizon_yr, 100 * r.dC_amb_rel, color=INK, lw=1.1, marker="D", ms=2.8)
    ax.plot(rob6.horizon_yr, 100 * rob6.dC_amb_rel, color=INK, lw=1.0, ls=(0, (4, 2)), marker="D", ms=2.8, mfc="white")
    ax.set_ylim(0, None)
    ax.set_ylabel("Cost of metric ambiguity\n$\\Delta C_{amb}$ / min$_m C^*_m$ (%)")
    for ax, letter in zip(axes, "ab"):
        ax.set_xticks(W.HORIZONS)
        ax.set_xticklabels([f"{h:g}" for h in W.HORIZONS])
        ax.set_xlabel("Time horizon $T_H$ (yr)")
        grid(ax)
        panel_label(ax, letter, dx=-0.14, dy=1.08)
    handles = [Line2D([], [], color=c, marker=mk, ms=3, lw=1.1, label=f"Least cost, {lab}") for c, mk, lab in METRIC_STYLE.values()]
    handles += [Line2D([], [], color=INK, marker="D", ms=3, lw=1.0, label="Simultaneous compliance"),
                Line2D([], [], color=MUTED, lw=1.1, label="Deployment timing free"),
                Line2D([], [], color=MUTED, lw=1.0, ls=(0, (4, 2)), label="All measures at $t$ = 0")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1), fontsize=5.8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "figW9_2_cost")


def fig_temperature():
    ser = pd.read_csv(W.OUT / "series.csv.gz")
    ser = ser[ser.caps == "capped"]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.38 * DOUBLE), sharey=True)
    for ax, h, letter in zip(axes, (50.0, 100.0), "ab"):
        D = W.schedule(h, True)
        t = W.SERIES_T
        ax.plot(t, 1e3 * D.dte.eval(t), color=MUTED, lw=1.0, label="No measures")
        for k, (m, (c, mk, lab)) in enumerate(METRIC_STYLE.items()):
            x = ser[(ser.horizon_yr == h) & (ser.schedule == m)].sort_values("t_yr")
            ax.plot(x.t_yr, 1e3 * x.dT_net_K, color=c, lw=1.2, marker=mk, ms=2.6,
                    markevery=(0.02 + 0.03 * k, 0.1), label=f"Least cost, {lab}")
        x = ser[(ser.horizon_yr == h) & (ser.schedule == "all three")].sort_values("t_yr")
        if len(x):
            ax.plot(x.t_yr, 1e3 * x.dT_net_K, color=INK, lw=1.1, ls=(0, (4, 2)), label="Simultaneous compliance")
        ax.axhline(0.0, color=INK, lw=0.5)
        ax.axvline(h, color=COLOURS["grid"], lw=0.8, ls=":")
        ax.set_xlim(0, 200)
        ax.set_xlabel("Year from present")
        grid(ax, "y")
        panel_label(ax, letter, dx=-0.12, dy=1.08)
    axes[0].set_ylabel("Net warming $\\Delta T_{net}$ (mK)")
    # lower right of panel a: every curve is positive there, so the legend hides no data
    axes[0].legend(loc="lower right", fontsize=5.6)
    fig.tight_layout()
    save(fig, "figW9_3_temperature")


def fig_path():
    pf = pd.read_csv(W.OUT / "path_frontier.csv")
    rf = pd.read_csv(W.OUT / "residual_frontier.csv")
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 0.62 * DOUBLE))
    for j, h in enumerate(W.PATH_TH):
        ax = axes[0, j]
        for m, (c, mk, lab) in METRIC_STYLE.items():
            g = pf[(pf.horizon_yr == h) & (pf.metric == m) & (pf.kind == "band")].sort_values("level_mK")
            ax.plot(g.level_mK, g.cost_rel, color=c, lw=1.2, marker=mk, ms=2.6, label=lab)
        ax.axhline(1.0, color=INK, lw=0.5)
        ax.set_xlabel("Band $\\varepsilon$: $|\\Delta T_{net}(t)| \\leq \\varepsilon$ on $[0, T_H]$ (mK)")
        ax.set_ylabel("Cost / least cost without the band" if j == 0 else "")
        grid(ax)
        panel_label(ax, "ab"[j], dx=-0.14, dy=1.1)
        ax = axes[1, j]
        for m, (c, mk, lab) in METRIC_STYLE.items():
            g = rf[(rf.horizon_yr == h) & (rf.metric == m)].sort_values("K_rel")
            ax.plot(g.K_rel, 100 * g.residual_warming_share, color=c, lw=1.2, marker=mk, ms=2.6, label=lab)
        ax.set_xlabel("Budget / least cost")
        ax.set_ylabel("Residual warming relative\nto no measures (%)" if j == 0 else "")
        ax.set_ylim(0, None)
        grid(ax)
        panel_label(ax, "cd"[j], dx=-0.14, dy=1.1)
    axes[0, 1].legend(loc="upper right", fontsize=5.8)
    fig.tight_layout()
    save(fig, "figW9_4_path")


def main() -> int:
    configure()
    fig_schedules()
    fig_cost()
    fig_temperature()
    fig_path()
    print("figures done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
