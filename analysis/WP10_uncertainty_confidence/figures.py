"""WP10 figures (figures/), non-fossil methane, all measures at t = 0, with caps.

  figW10_1_montecarlo  one column per metric: top, median and 5-95 % range of the least cost over
                       the 512 draws (attainable draws) against TH, with the central estimate;
                       bottom, share of draws not attainable within capacity. Layout: cost
                       distribution with the central estimate, extended over TH.
  figW10_2_sobol       first- and total-order Sobol indices, TH = 100 yr, n_base = 320: top, least
                       cost (CRF, CT; endpoint temperature has no cost at 100 yr); bottom, coverage
                       (all three metrics).
  figW10_3_confidence  one column per metric: top, confidence ceiling against TH, covariance limit
                       (dashed) and attainable within capacity (solid), and the metric-robust
                       ceiling (all three metrics at once, diamonds, 20 and 50 yr); bottom,
                       guaranteed cost relative to neutrality in expectation against the
                       confidence demanded, for TH = 20, 50, 100 yr.

Colours: each metric alone in its own column (WP5 metric colours, one series per panel, so no
categorical comparison inside a panel); TH as WP6's one-hue ordinal blue ramp; Sobol bars in the
shared COLOURS exp_long / exp_short. No method notes inside the figures.
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import wp10 as W  # noqa: E402
from common import COLOURS, DOUBLE, configure, panel_label  # noqa: E402  (upstream, read-only)

INK, MUTED = "#2a2a2a", "#7a7a7a"
METRIC_STYLE = {"CRF": ("#0000ff", "o", "Cumulative radiative forcing"),
                "dT": ("#ff8c00", "s", "End-of-horizon temperature"),
                "CT": ("#800080", "^", "Cumulative temperature")}
TH_RAMP = {20.0: "#0000ff", 50.0: "#008000", 100.0: "#ff8c00"}
#: one marker per horizon, so the horizon stays identifiable in grey-scale print
TH_MARKER = {20.0: "o", 50.0: "s", 100.0: "^"}


def save(fig, name):
    W.FIG.mkdir(exist_ok=True)
    fig.savefig(W.FIG / f"{name}.pdf")
    fig.savefig(W.FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"  figure -> figures/{name}.pdf")


def grid(ax, axis="both"):
    ax.grid(True, axis=axis, color=COLOURS["grid"], lw=0.4, zorder=0)
    ax.set_axisbelow(True)


def ticks(ax):
    ax.set_xticks(W.HORIZONS)
    ax.set_xticklabels([f"{h:g}" for h in W.HORIZONS], fontsize=5.6)


def fig_montecarlo():
    sm = pd.read_csv(W.OUT / "mc_summary.csv")
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 0.6 * DOUBLE), sharex=True,
                             gridspec_kw=dict(height_ratios=(2.2, 1.0)))
    top = float(np.nanmax(sm.cost_p95_bn_usd)) / 1e3
    for j, m in enumerate(W.METRICS):
        c, mk, title = METRIC_STYLE[m]
        d = sm[sm.metric == m].sort_values("horizon_yr")
        ok = d.cost_p50_bn_usd.notna() & (d.share_unattainable < 0.5)
        ax = axes[0, j]
        ax.fill_between(d.horizon_yr[ok], d.cost_p05_bn_usd[ok] / 1e3, d.cost_p95_bn_usd[ok] / 1e3, color=c,
                        alpha=0.22, lw=0, zorder=2)
        ax.plot(d.horizon_yr[ok], d.cost_p50_bn_usd[ok] / 1e3, color=c, lw=1.2, marker=mk, ms=3, zorder=3)
        cen = d.cost_central_bn_usd.notna()
        ax.plot(d.horizon_yr[cen], d.cost_central_bn_usd[cen] / 1e3, color=INK, lw=0.9, ls=(0, (4, 2)), zorder=3)
        ax.set_ylim(0, top * 1.05)
        grid(ax)
        panel_label(ax, "abc"[j], dx=-0.14, dy=1.08)
        if j == 0:
            ax.set_ylabel("Least cost (trillion USD)")
        axb = axes[1, j]
        axb.bar(d.horizon_yr, 100 * d.share_unattainable, width=6.0, color=c, zorder=3)
        axb.set_ylim(0, 105)
        grid(axb, "y")
        ticks(axb)
        axb.set_xlabel("Time horizon $T_H$ (yr)")
        if j == 0:
            axb.set_ylabel("Draws not attainable\nwithin capacity (%)")
    h = [Line2D([], [], color=MUTED, lw=1.2, marker="o", ms=3, label="Median over draws"),
         plt.Rectangle((0, 0), 1, 1, color=MUTED, alpha=0.22, label="5–95 % range"),
         Line2D([], [], color=INK, lw=0.9, ls=(0, (4, 2)), label="Central estimate")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), fontsize=5.8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "figW10_1_montecarlo")


def fig_sobol():
    s = pd.read_csv(W.OUT / "sobol.csv")
    s = s[(s.n_base == W.N_SOBOL[-1]) & (s.horizon_yr == 100.0)]
    fig = plt.figure(figsize=(DOUBLE, 0.72 * DOUBLE))
    gs = fig.add_gridspec(2, 3)
    panels = [((0, 0), "CRF", "cost"), ((0, 1), "CT", "cost"),
              ((1, 0), "CRF", "coverage"), ((1, 1), "dT", "coverage"), ((1, 2), "CT", "coverage")]
    names = [p.name for p in W.PARAMS]
    for k, ((r, c), m, q) in enumerate(panels):
        ax = fig.add_subplot(gs[r, c])
        d = s[(s.metric == m) & (s.output == q)].set_index("parameter").loc[names]
        order = np.argsort(d.ST.values)
        y = np.arange(len(names))
        ax.barh(y + 0.19, d.ST.values[order], height=0.36, color=COLOURS["exp_long"], lw=0, label="Total order",
                zorder=3)
        ax.barh(y - 0.19, d.S1.values[order], height=0.36, color=COLOURS["exp_short"], lw=0, label="First order",
                zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels([names[i] for i in order], fontsize=5.2)
        ax.set_xlim(0, 0.62)
        ax.set_xlabel("Share of variance in least cost" if q == "cost" else "Share of variance in coverage",
                      fontsize=5.8)
        grid(ax, "x")
        panel_label(ax, "abcde"[k], dx=-0.62, dy=1.08)
        if k == 0:
            hl = ax.get_legend_handles_labels()
    fig.legend(*hl, loc="upper right", bbox_to_anchor=(0.93, 0.85), fontsize=6.0, frameon=False)
    fig.subplots_adjust(left=0.18, right=0.98, wspace=1.05, hspace=0.55, top=0.93, bottom=0.08)
    save(fig, "figW10_2_sobol")


def fig_confidence():
    cf = pd.read_csv(W.OUT / "confidence.csv")
    pf = pd.read_csv(W.OUT / "premium.csv")
    joint = cf[cf.rows == "all three"]
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 0.62 * DOUBLE))
    for j, m in enumerate(W.METRICS):
        c, mk, title = METRIC_STYLE[m]
        d = cf[cf.rows == m].sort_values("horizon_yr")
        ax = axes[0, j]
        ax.plot(d.horizon_yr, 100 * d.eta_cov, color=c, ls=(0, (4, 2)), lw=1.0, zorder=3)
        ok = d.eta_max_capped.notna()
        ax.plot(d.horizon_yr[ok], 100 * d.eta_max_capped[ok], color=c, lw=1.2, marker=mk, ms=3, zorder=3)
        jj = joint[joint.eta_max_capped.notna()]
        ax.scatter(jj.horizon_yr, 100 * jj.eta_max_capped, marker="D", s=14, color=INK, zorder=4)
        ax.set_ylim(0, 102)
        ticks(ax)
        ax.set_xlabel("Time horizon $T_H$ (yr)")
        grid(ax)
        panel_label(ax, "abc"[j], dx=-0.14, dy=1.08)
        if j == 0:
            ax.set_ylabel("Confidence ceiling (%)")
        axb = axes[1, j]
        for h, col in TH_RAMP.items():
            p = pf[(pf.rows == m) & (pf.horizon_yr == h)].sort_values("eta")
            if len(p) > 1:
                axb.plot(100 * p.eta[p.eta > 0], 100 * p.premium[p.eta > 0], color=col, lw=1.1, marker=TH_MARKER[h],
                         ms=2.6,
                         zorder=3)
        axb.set_xlim(48, 70)
        axb.set_ylim(0, 150)
        axb.set_xlabel("Confidence demanded (%)")
        grid(axb)
        panel_label(axb, "def"[j], dx=-0.14, dy=1.08)
        if j == 0:
            axb.set_ylabel("Cost above neutrality\nin expectation (%)")
    h = [Line2D([], [], color=MUTED, lw=1.0, ls=(0, (4, 2)), label="Covariance limit"),
         Line2D([], [], color=MUTED, lw=1.2, marker="o", ms=3, label="Attainable within capacity"),
         Line2D([], [], color=INK, marker="D", ls="none", ms=3.5, label="All three metrics at once")]
    h += [Line2D([], [], color=col, lw=1.1, marker=TH_MARKER[th], ms=2.6, label=f"$T_H$ = {th:g} yr")
          for th, col in TH_RAMP.items()]
    fig.legend(handles=h, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.01), fontsize=5.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "figW10_3_confidence")


def main() -> int:
    configure()
    fig_montecarlo()
    fig_sobol()
    fig_confidence()
    print("figures done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
